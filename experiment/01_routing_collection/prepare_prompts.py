"""步骤 1：固定随机种子，从四类数据集中抽样构建 1000 条单轮请求 `prompts.jsonl`。

四类请求：
- `chat`    : UltraChat-200k (test_sft 首轮用户输入)
- `math`    : GSM8K (test)
- `code`    : HumanEval (全部 164 题，剩余配额均分给其余类别)
- `longdoc` : LongBench (qasper, multifieldqa_en, multifieldqa_zh, gov_report，超长上下文中间截断)
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random

LONGBENCH_SUBSETS = {
    "qasper": "Read the following paper and answer the question in detail.",
    "multifieldqa_en": "Read the following text and answer the question in detail.",
    "multifieldqa_zh": "阅读以下文字并详细回答问题。",
    "gov_report": "Write a detailed summary of the following report.",
}
CATEGORY_DIRS = {
    "chat": "ultrachat_200k",
    "math": "gsm8k",
    "code": "humaneval",
    "longdoc": "LongBench",
}
DATA_EXTS = (".parquet", ".jsonl", ".json", ".jsonl.gz")


def find_files(root: str, must_contain=(), must_not_contain=()):
    out = []
    for path in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        rel = os.path.relpath(path, root).lower()
        if not os.path.isfile(path) or not rel.endswith(DATA_EXTS):
            continue
        if all(s in rel for s in must_contain) and not any(s in rel for s in must_not_contain):
            out.append(path)
    return sorted(out)


def read_file(path: str):
    low = path.lower()
    if low.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    opener = gzip.open if low.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        if low.endswith(".json"):
            data = json.load(f)
            if isinstance(data, dict):
                data = data.get("data") or data.get("rows") or next(iter(data.values()), [])
            return list(data)
        return [json.loads(line) for line in f if line.strip()]


def read_records(root: str, field: str, must_contain=(), must_not_contain=()):
    files = find_files(root, must_contain, must_not_contain)
    rows = []
    for path in files:
        rows += [r for r in read_file(path) if isinstance(r, dict) and field in r]
    if not rows:
        found = "\n  ".join(find_files(root)) or "(no data files)"
        raise SystemExit(
            f"no records with field '{field}' under {root} "
            f"(must contain {must_contain}, must not contain {must_not_contain}).\nFound:\n  {found}"
        )
    return rows, files


def allocate(total: int, capacity: dict):
    quota = {k: 0 for k in capacity}
    left = min(total, sum(capacity.values()))
    while left > 0:
        open_keys = [k for k in capacity if quota[k] < capacity[k]]
        share, extra = divmod(left, len(open_keys))
        for i, k in enumerate(open_keys):
            add = min(share + (1 if i < extra else 0), capacity[k] - quota[k])
            quota[k] += add
            left -= add
    return quota


def pool_chat(root: str, rng: random.Random):
    rows, files = read_records(root, "prompt", must_contain=("test_sft",))
    seen, items = set(), []
    for r in rows:
        text = str(r["prompt"]).strip()
        if 20 <= len(text) <= 4000 and text not in seen:
            seen.add(text)
            items.append(("ultrachat", text))
    rng.shuffle(items)
    return items, files


def pool_math(root: str, rng: random.Random):
    rows, files = read_records(root, "question", must_contain=("test",), must_not_contain=("socratic",))
    suffix = "\nPlease reason step by step, and put the final answer after ####."
    items = list(dict.fromkeys(("gsm8k", r["question"] + suffix) for r in rows))
    rng.shuffle(items)
    return items, files


def pool_code(root: str, rng: random.Random):
    rows, files = read_records(root, "prompt")
    seen, items = set(), []
    head = "Complete the following Python function and explain your implementation.\n\n```python\n"
    for r in rows:
        key = r.get("task_id", r["prompt"])
        if key not in seen:
            seen.add(key)
            items.append(("humaneval", head + r["prompt"] + "```"))
    rng.shuffle(items)
    return items, files


def truncate_middle(tok, text: str, max_tokens: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    half = max_tokens // 2
    return tok.decode(ids[:half]) + "\n...\n" + tok.decode(ids[-half:])


def pool_longdoc(root: str, rng: random.Random, quota: int, tok, max_prompt_tokens: int):
    subsets, files = {}, []
    for subset in LONGBENCH_SUBSETS:
        paths = [p for p in find_files(root) if os.path.basename(p).lower() == f"{subset}.jsonl"]
        if not paths:
            raise SystemExit(f"{subset}.jsonl not found under {root}; was LongBench data.zip unzipped?")
        rows = read_file(paths[0])
        rng.shuffle(rows)
        subsets[subset] = rows
        files.append(paths[0])
    take = allocate(min(quota, sum(len(v) for v in subsets.values())), {s: len(v) for s, v in subsets.items()})
    items = []
    for subset, rows in subsets.items():
        instruction = LONGBENCH_SUBSETS[subset]
        for r in rows[: take[subset]]:
            context = truncate_middle(tok, r["context"], max_prompt_tokens - 512)
            question = (r.get("input") or "").strip()
            prompt = (
                f"{instruction}\n\n{context}\n\nQuestion: {question}\nAnswer:"
                if question else f"{instruction}\n\n{context}\n\nSummary:"
            )
            items.append((f"longbench/{subset}", prompt))
    return items, files


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="model/DeepSeek-V2-Lite-Chat", help="本地模型目录（仅加载分词器）")
    ap.add_argument("--data-root", default="dataset", help="下载的数据集根目录")
    ap.add_argument("--out", default="prompts.jsonl", help="输出的请求 JSONL 文件路径")
    ap.add_argument("--total", type=int, default=1000)
    ap.add_argument("--quota", nargs="*", default=[], metavar="CAT=N")
    ap.add_argument("--max-prompt-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="仅检查数据集与分布，不写入文件")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cat_root = lambda cat: os.path.join(args.data_root, CATEGORY_DIRS[cat])
    cat_rng = lambda cat: random.Random(f"{args.seed}-{cat}")

    pools, sources = {}, {}
    pools["chat"], sources["chat"] = pool_chat(cat_root("chat"), cat_rng("chat"))
    pools["math"], sources["math"] = pool_math(cat_root("math"), cat_rng("math"))
    pools["code"], sources["code"] = pool_code(cat_root("code"), cat_rng("code"))

    longdoc_cap = 0
    for subset in LONGBENCH_SUBSETS:
        paths = [p for p in find_files(cat_root("longdoc")) if os.path.basename(p).lower() == f"{subset}.jsonl"]
        longdoc_cap += len(read_file(paths[0])) if paths else 0
    capacity = {cat: len(pools[cat]) for cat in ("chat", "math", "code")}
    capacity["longdoc"] = longdoc_cap

    fixed = {}
    for item in args.quota:
        cat, n = item.split("=")
        if cat not in CATEGORY_DIRS:
            raise SystemExit(f"unknown category {cat}; choose from {list(CATEGORY_DIRS)}")
        fixed[cat] = min(int(n), capacity[cat])
    free = {c: capacity[c] for c in CATEGORY_DIRS if c not in fixed}
    quota = {**fixed, **allocate(args.total - sum(fixed.values()), free)}

    groups = {cat: pools[cat][: quota[cat]] for cat in ("chat", "math", "code")}
    groups["longdoc"], sources["longdoc"] = pool_longdoc(
        cat_root("longdoc"), cat_rng("longdoc"), quota["longdoc"], tok, args.max_prompt_tokens
    )

    for cat in CATEGORY_DIRS:
        items = groups[cat]
        lens = sorted(len(tok.encode(p, add_special_tokens=False)) for _, p in items) or [0]
        print(f"{cat:8s} {len(items):5d} / {capacity[cat]:6d}  tokens min/med/max = {lens[0]}/{lens[len(lens)//2]}/{lens[-1]}")
    print(f"total    {sum(len(v) for v in groups.values()):5d}")
    if args.check:
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for cat in CATEGORY_DIRS:
            for i, (source, prompt) in enumerate(groups[cat]):
                rec = {"id": f"{cat}-{i:04d}", "category": cat, "source": source, "prompt": prompt}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
