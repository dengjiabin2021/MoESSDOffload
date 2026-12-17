"""实验三（数据准备步骤 1）：从 `dataset/` 构建预取神经网络的 1,500 条离线训练池与 400 条纯文本独立测试集。

生成文件（默认保存在 `data/prefetch_activations/prompts/`）：
1. `train_pool_prompts.jsonl`（默认 1,500 条，四大类各 375 条）：
   用于运行 `collect_activations.py` 提取 Router 前激活向量与完整路由分数，后续训练时再按需切分为 train / val。
2. `test_prompts.jsonl`（默认 400 条，四大类各 100 条）：
   严格与训练池零重叠的纯文本独立测试集，无需提前采集庞大的中间激活，留作模型定型后的在线评测与端到端系统测试。
3. `manifest.json`：记录各类别、各语种、各数据源的实际抽样条数与随机种子。

四大类数据源配比：
- `chat`    : 英文 UltraChat-200k (train_sft / test_sft) + 中文 COIG-CQIA，中英各占 50%
- `math`    : GSM8K (训练池取 train split，测试集取 test split)
- `code`    : 训练池取 CodeAlpaca-20k，测试集取 HumanEval
- `longdoc` : LongBench 英文子集 (qasper, multifieldqa_en, gov_report, multi_news) + 中文子集 (multifieldqa_zh, dureader, vcsum)，中英各占 50%

用法（在项目根目录下执行）：
  python experiment/03_prefetch_predictor/data_collection/prepare_prompts.py --model deepseek --check
  python experiment/03_prefetch_predictor/data_collection/prepare_prompts.py --model deepseek
"""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import gzip
import json
import os
from pathlib import Path
import random
from typing import Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = PROJECT_ROOT / "model"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "dataset"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "prefetch_activations" / "prompts"

MODEL_ALIASES = {
    "deepseek": "DeepSeek-V2-Lite-Chat",
    "deepseek-v2-lite": "DeepSeek-V2-Lite-Chat",
    "deepseek-v2-lite-chat": "DeepSeek-V2-Lite-Chat",
    "qwen": "Qwen1.5-MoE-A2.7B-Chat",
    "qwen1.5-moe": "Qwen1.5-MoE-A2.7B-Chat",
    "qwen1.5-moe-a2.7b-chat": "Qwen1.5-MoE-A2.7B-Chat",
}


def resolve_tokenizer_model_dir(model_arg: str) -> Path:
    """根据传入的模型简称 (deepseek/qwen) 或路径解析分词器目录；未指定时自动查找 model/ 下已下载的模型。"""
    if model_arg:
        key = MODEL_ALIASES.get(model_arg.strip().lower())
        if key:
            return MODEL_ROOT / key
        p = Path(model_arg)
        return p if p.is_dir() else (MODEL_ROOT / model_arg)

    for folder_name in ("DeepSeek-V2-Lite-Chat", "Qwen1.5-MoE-A2.7B-Chat"):
        cand = MODEL_ROOT / folder_name
        if (cand / "config.json").is_file():
            return cand
    if MODEL_ROOT.is_dir():
        for sub in sorted(MODEL_ROOT.iterdir()):
            if sub.is_dir() and (sub / "tokenizer_config.json").is_file():
                return sub
    raise SystemExit(
        f"未在 {MODEL_ROOT} 下检测到已下载的模型分词器；请先运行 `bash model/download_models.sh deepseek`，"
        "或通过 `--model <路径>` 指定，或加 `--no-tokenizer` 仅做数据集预检。"
    )

DATA_EXTS = (".parquet", ".jsonl", ".json", ".jsonl.gz")

LONGBENCH_EN = {
    "qasper": "Read the following paper and answer the question in detail.",
    "multifieldqa_en": "Read the following text and answer the question in detail.",
    "gov_report": "Write a detailed summary of the following report.",
    "multi_news": "Write a concise summary of the following news articles.",
}
LONGBENCH_ZH = {
    "multifieldqa_zh": "请阅读以下材料并详细回答问题。",
    "dureader": "请根据以下参考文档详细回答问题。",
    "vcsum": "请对以下会议记录撰写详细摘要。",
}


def find_files(root: Path, must_contain: Sequence[str] = (), must_not_contain: Sequence[str] = ()) -> List[Path]:
    out: List[Path] = []
    for path_str in glob.glob(str(root / "**" / "*"), recursive=True):
        path = Path(path_str)
        if not path.is_file():
            continue
        rel = str(path.relative_to(root)).lower()
        if not rel.endswith(DATA_EXTS):
            continue
        if all(s in rel for s in must_contain) and not any(s in rel for s in must_not_contain):
            out.append(path)
    return sorted(out)


def read_records_from_file(path: Path) -> List[Dict]:
    low = path.name.lower()
    if low.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    opener = gzip.open if low.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        if low.endswith(".json"):
            data = json.load(f)
            if isinstance(data, dict):
                data = data.get("data") or data.get("rows") or next(iter(data.values()), [])
            return [r for r in data if isinstance(r, dict)]
        return [json.loads(line) for line in f if line.strip()]


def allocate_quota(total: int, capacities: Dict[str, int]) -> Dict[str, int]:
    """将 total 尽可能均匀地分配给各子集；容量不足的子集将剩余配额让给其他子集。"""
    quota = {k: 0 for k in capacities}
    left = min(total, sum(capacities.values()))
    while left > 0:
        avail_keys = [k for k in capacities if quota[k] < capacities[k]]
        if not avail_keys:
            break
        share, extra = divmod(left, len(avail_keys))
        for i, k in enumerate(avail_keys):
            add = min(share + (1 if i < extra else 0), capacities[k] - quota[k])
            quota[k] += add
            left -= add
    return quota


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def extract_instruction_prompt(rec: Dict) -> str:
    """兼容 instruction + input / prompt / messages 等常见开源指令格式。"""
    if "instruction" in rec:
        inst = str(rec.get("instruction") or "").strip()
        inp = str(rec.get("input") or "").strip()
        return f"{inst}\n\n{inp}".strip() if inp else inst
    if "prompt" in rec and isinstance(rec["prompt"], str):
        return rec["prompt"].strip()
    if "messages" in rec and isinstance(rec["messages"], list):
        for msg in rec["messages"]:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content") or "").strip()
    return ""


# ============================================================================
# 四大类样本池构建（返回严格不重叠的 train_items 与 test_items）
# 每项格式: {"category": ..., "lang": "en"|"zh", "source": ..., "prompt": ...}
# ============================================================================

def build_chat(dataset_root: Path, seed: int, train_n: int, test_n: int) -> Tuple[List[Dict], List[Dict]]:
    uc_root = dataset_root / "ultrachat_200k"
    coig_root = dataset_root / "coig_cqia"

    def load_ultrachat(split_tag: str, rng: random.Random) -> List[str]:
        files = find_files(uc_root, must_contain=(split_tag,))
        if not files:
            raise SystemExit(f"未在 {uc_root} 下找到包含 '{split_tag}' 的数据文件，请先运行 bash dataset/download_datasets.sh")
        seen, prompts = set(), []
        for f in files:
            for r in read_records_from_file(f):
                text = extract_instruction_prompt(r)
                norm = normalize_text(text)
                if 20 <= len(text) <= 4000 and norm not in seen:
                    seen.add(norm)
                    prompts.append(text)
        rng.shuffle(prompts)
        return prompts

    en_train_pool = load_ultrachat("train_sft", random.Random(f"{seed}-chat-en-train"))
    en_test_raw = load_ultrachat("test_sft", random.Random(f"{seed}-chat-en-test"))

    coig_files = find_files(coig_root)
    if not coig_files:
        raise SystemExit(f"未在 {coig_root} 下找到 COIG-CQIA 数据文件，请先运行 bash dataset/download_datasets.sh coig")
    zh_seen, zh_all = set(), []
    for f in coig_files:
        source_tag = f.stem
        for r in read_records_from_file(f):
            text = extract_instruction_prompt(r)
            norm = normalize_text(text)
            if 15 <= len(text) <= 4000 and norm not in zh_seen:
                zh_seen.add(norm)
                zh_all.append((f"coig_cqia/{source_tag}", text))
    random.Random(f"{seed}-chat-zh").shuffle(zh_all)

    en_train_n, zh_train_n = train_n - train_n // 2, train_n // 2
    en_test_n, zh_test_n = test_n - test_n // 2, test_n // 2

    train_en = en_train_pool[:en_train_n]
    used_en = {normalize_text(x) for x in train_en}
    test_en = [x for x in en_test_raw if normalize_text(x) not in used_en][:en_test_n]

    train_zh = zh_all[:zh_train_n]
    used_zh = {normalize_text(x) for _, x in train_zh}
    test_zh = [(src, x) for src, x in zh_all[zh_train_n:] if normalize_text(x) not in used_zh][:zh_test_n]

    if len(train_en) < en_train_n or len(test_en) < en_test_n or len(train_zh) < zh_train_n or len(test_zh) < zh_test_n:
        raise SystemExit("Chat 数据集可用样本数不足，请检查 ultrachat_200k 与 coig_cqia 下载是否完整")

    train_items = (
        [{"category": "chat", "lang": "en", "source": "ultrachat_200k/train_sft", "prompt": p} for p in train_en]
        + [{"category": "chat", "lang": "zh", "source": src, "prompt": p} for src, p in train_zh]
    )
    test_items = (
        [{"category": "chat", "lang": "en", "source": "ultrachat_200k/test_sft", "prompt": p} for p in test_en]
        + [{"category": "chat", "lang": "zh", "source": src, "prompt": p} for src, p in test_zh]
    )
    return train_items, test_items


def build_math(dataset_root: Path, seed: int, train_n: int, test_n: int) -> Tuple[List[Dict], List[Dict]]:
    gsm_root = dataset_root / "gsm8k"
    suffix = "\nPlease reason step by step, and put the final answer after ####."

    def load_gsm(split_tag: str, rng: random.Random) -> List[str]:
        files = find_files(gsm_root, must_contain=(split_tag,), must_not_contain=("socratic",))
        if not files:
            raise SystemExit(f"未在 {gsm_root} 下找到 GSM8K '{split_tag}' split")
        seen, out = set(), []
        for f in files:
            for r in read_records_from_file(f):
                q = str(r.get("question") or "").strip()
                if q:
                    text = q + suffix
                    norm = normalize_text(text)
                    if norm not in seen:
                        seen.add(norm)
                        out.append(text)
        rng.shuffle(out)
        return out

    tr_pool = load_gsm("train", random.Random(f"{seed}-math-train"))
    te_pool = load_gsm("test", random.Random(f"{seed}-math-test"))

    train_sel = tr_pool[:train_n]
    used = {normalize_text(x) for x in train_sel}
    test_sel = [x for x in te_pool if normalize_text(x) not in used][:test_n]
    if len(train_sel) < train_n or len(test_sel) < test_n:
        raise SystemExit(f"GSM8K 样本不足: train={len(train_sel)}/{train_n}, test={len(test_sel)}/{test_n}")

    return (
        [{"category": "math", "lang": "en", "source": "gsm8k/train", "prompt": p} for p in train_sel],
        [{"category": "math", "lang": "en", "source": "gsm8k/test", "prompt": p} for p in test_sel],
    )


def build_code(dataset_root: Path, seed: int, train_n: int, test_n: int) -> Tuple[List[Dict], List[Dict]]:
    ca_root = dataset_root / "codealpaca_20k"
    he_root = dataset_root / "humaneval"

    he_files = find_files(he_root)
    if not he_files:
        raise SystemExit(f"未在 {he_root} 下找到 HumanEval 数据文件")
    he_head = "Complete the following Python function and explain your implementation.\n\n```python\n"
    seen_task, he_items = set(), []
    for f in he_files:
        for r in read_records_from_file(f):
            if "prompt" not in r:
                continue
            key = r.get("task_id", r["prompt"])
            if key not in seen_task:
                seen_task.add(key)
                he_items.append(he_head + str(r["prompt"]) + "```")
    random.Random(f"{seed}-code-test").shuffle(he_items)
    if len(he_items) < test_n:
        raise SystemExit(f"HumanEval 题量 ({len(he_items)}) 小于请求的测试集数量 ({test_n})")
    test_sel = he_items[:test_n]
    test_norms = {normalize_text(x) for x in test_sel}

    ca_files = find_files(ca_root)
    if not ca_files:
        raise SystemExit(f"未在 {ca_root} 下找到 CodeAlpaca-20k 数据文件")
    seen_ca, ca_items = set(), []
    for f in ca_files:
        for r in read_records_from_file(f):
            text = extract_instruction_prompt(r)
            norm = normalize_text(text)
            if 20 <= len(text) <= 4000 and norm not in seen_ca and norm not in test_norms:
                seen_ca.add(norm)
                ca_items.append(text)
    random.Random(f"{seed}-code-train").shuffle(ca_items)
    if len(ca_items) < train_n:
        raise SystemExit(f"CodeAlpaca-20k 可用样本 ({len(ca_items)}) 小于 {train_n}")
    train_sel = ca_items[:train_n]

    return (
        [{"category": "code", "lang": "en", "source": "codealpaca_20k", "prompt": p} for p in train_sel],
        [{"category": "code", "lang": "en", "source": "humaneval", "prompt": p} for p in test_sel],
    )


def prompt_fits(tok, text: str, max_tokens: int, lang: str) -> bool:
    """判断 prompt 是否不超过 max_tokens 词元；超长则跳过（不截断）。

    有分词器时按真实词元数判断；--no-tokenizer 时用字符数保守估计（英文约 3.5 字符/词元，中文约 1.2 字符/词元）。
    """
    if tok is None:
        chars_per_token = 1.2 if lang == "zh" else 3.5
        return len(text) / chars_per_token <= max_tokens
    return len(tok.encode(text, add_special_tokens=False)) <= max_tokens


def build_longdoc(
    dataset_root: Path,
    seed: int,
    train_n: int,
    test_n: int,
    tok,
    max_prompt_tokens: int,
) -> Tuple[List[Dict], List[Dict]]:
    lb_root = dataset_root / "LongBench"
    all_files = find_files(lb_root)

    def load_group(subsets_cfg: Dict[str, str], lang: str) -> Dict[str, List[Dict]]:
        def format_row(sub: str, row: Dict) -> Dict:
            inst = subsets_cfg[sub]
            ctx = str(row["context"])
            q = str(row.get("input") or "").strip()
            if lang == "zh":
                prompt = f"{inst}\n\n{ctx}\n\n问题：{q}\n回答：" if q else f"{inst}\n\n{ctx}\n\n摘要："
            else:
                prompt = f"{inst}\n\n{ctx}\n\nQuestion: {q}\nAnswer:" if q else f"{inst}\n\n{ctx}\n\nSummary:"
            return {"category": "longdoc", "lang": lang, "source": f"longbench/{sub}", "prompt": prompt}

        loaded: Dict[str, List[Dict]] = {}
        for sub in subsets_cfg:
            matches = [p for p in all_files if p.name.lower() == f"{sub}.jsonl"]
            if not matches:
                raise SystemExit(f"未在 {lb_root} 下找到 {sub}.jsonl，请检查 LongBench data.zip 是否已解压")
            rows = [r for r in read_records_from_file(matches[0]) if r.get("context")]
            dedup, seen = [], set()
            for r in rows:
                sig = normalize_text(str(r.get("context", ""))[:500] + "|" + str(r.get("input", "")))
                if sig not in seen:
                    seen.add(sig)
                    dedup.append(r)
            random.Random(f"{seed}-longdoc-{sub}").shuffle(dedup)
            formatted = [format_row(sub, r) for r in dedup]
            kept = [it for it in formatted if prompt_fits(tok, it["prompt"], max_prompt_tokens, lang)]
            print(
                f"  [longdoc/{sub}] 可用 {len(kept)}/{len(formatted)} 条 "
                f"(跳过 {len(formatted) - len(kept)} 条超过 {max_prompt_tokens} 词元的 prompt)",
                flush=True,
            )
            loaded[sub] = kept
        return loaded

    def sample_from_loaded(loaded: Dict[str, List[Dict]], lang: str, n_tr: int, n_te: int) -> Tuple[List[Dict], List[Dict]]:
        te_quota = allocate_quota(n_te, {s: len(v) for s, v in loaded.items()})
        rem_caps = {s: len(loaded[s]) - te_quota[s] for s in loaded}
        tr_quota = allocate_quota(n_tr, rem_caps)
        if sum(te_quota.values()) < n_te or sum(tr_quota.values()) < n_tr:
            raise SystemExit(f"LongBench ({lang}) 可用样本不足: train={sum(tr_quota.values())}/{n_tr}, test={sum(te_quota.values())}/{n_te}")
        te_out, tr_out = [], []
        for sub, items in loaded.items():
            k_te, k_tr = te_quota[sub], tr_quota[sub]
            te_out.extend(items[:k_te])
            tr_out.extend(items[k_te : k_te + k_tr])
        return tr_out, te_out

    en_loaded = load_group(LONGBENCH_EN, "en")
    zh_loaded = load_group(LONGBENCH_ZH, "zh")
    en_avail = sum(len(v) for v in en_loaded.values())
    zh_avail = sum(len(v) for v in zh_loaded.values())

    # 尽量中英各半；若某一语种过滤后不足，自动把缺口补到另一语种
    te_lang = allocate_quota(test_n, {"en": en_avail, "zh": zh_avail})
    tr_lang = allocate_quota(train_n, {"en": en_avail - te_lang["en"], "zh": zh_avail - te_lang["zh"]})
    if sum(te_lang.values()) < test_n or sum(tr_lang.values()) < train_n:
        raise SystemExit(
            f"LongBench 总可用样本不足 (EN={en_avail}, ZH={zh_avail})，需要 train={train_n} + test={test_n}"
        )

    tr_en, te_en = sample_from_loaded(en_loaded, "en", tr_lang["en"], te_lang["en"])
    tr_zh, te_zh = sample_from_loaded(zh_loaded, "zh", tr_lang["zh"], te_lang["zh"])
    return tr_en + tr_zh, te_en + te_zh


def assign_ids(items: List[Dict], prefix: str = "") -> List[Dict]:
    counters: Counter = Counter()
    out = []
    for item in items:
        cat = item["category"]
        idx = counters[cat]
        counters[cat] += 1
        rid = f"{prefix}{cat}-{idx:04d}" if prefix else f"{cat}-{idx:04d}"
        out.append({"id": rid, **item})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT, help="原始数据集目录 (默认 dataset/)")
    ap.add_argument("--model", default="", help="用于统计 prompt 词元数（过滤超长样本）的模型简称 (deepseek | qwen) 或本地模型路径（留空则自动检测 model/ 下已下载的模型）")
    ap.add_argument("--no-tokenizer", action="store_true", help="不加载分词器（仅在未下载模型时快速检查数据集可用）")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="生成的 JSONL 保存目录")
    ap.add_argument("--train-total", type=int, default=1500, help="离线激活采集训练池总条数（须为 4 的倍数，默认 1500）")
    ap.add_argument("--test-total", type=int, default=400, help="纯文本独立测试集总条数（须为 4 的倍数，默认 400）")
    ap.add_argument("--max-prompt-tokens", type=int, default=6000, help="单条 prompt 最大词元数，超过的直接跳过不采样（默认 6000，预留解码 512 词元与不同分词器差异的余量）")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--check", action="store_true", help="仅检查各数据集并打印抽样统计，不写入文件")
    args = ap.parse_args()

    if args.train_total % 4 != 0 or args.test_total % 4 != 0:
        ap.error("--train-total 与 --test-total 必须是 4 的倍数，以便四大类别严格等权均分")

    tok = None
    resolved_model_dir = None
    if not args.no_tokenizer:
        resolved_model_dir = resolve_tokenizer_model_dir(args.model)
        if not resolved_model_dir.is_dir():
            raise SystemExit(f"未找到分词器模型目录 {resolved_model_dir}；请先通过 bash model/download_models.sh 下载对应模型")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(resolved_model_dir), trust_remote_code=True)

    tr_per_cat = args.train_total // 4
    te_per_cat = args.test_total // 4

    tr_chat, te_chat = build_chat(args.dataset_root, args.seed, tr_per_cat, te_per_cat)
    tr_math, te_math = build_math(args.dataset_root, args.seed, tr_per_cat, te_per_cat)
    tr_code, te_code = build_code(args.dataset_root, args.seed, tr_per_cat, te_per_cat)
    tr_long, te_long = build_longdoc(args.dataset_root, args.seed, tr_per_cat, te_per_cat, tok, args.max_prompt_tokens)

    train_records = assign_ids(tr_chat + tr_math + tr_code + tr_long, prefix="")
    test_records = assign_ids(te_chat + te_math + te_code + te_long, prefix="test-")

    # 严格零重叠校验
    train_set = {normalize_text(r["prompt"]) for r in train_records}
    test_set = {normalize_text(r["prompt"]) for r in test_records}
    overlap = train_set & test_set
    if overlap:
        raise RuntimeError(f"检测到训练池与测试集存在 {len(overlap)} 条重复 prompt！")

    for name, recs in (("train_pool", train_records), ("test", test_records)):
        by_cat = Counter(r["category"] for r in recs)
        by_lang = Counter(r["lang"] for r in recs)
        print(f"[{name:10s}] total={len(recs):4d} | by_category={dict(by_cat)} | by_lang={dict(by_lang)}")

    if args.check:
        print("预检通过（--check 模式未写入文件）。")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train_pool_prompts.jsonl"
    test_path = args.out_dir / "test_prompts.jsonl"

    for path, recs in ((train_path, train_records), (test_path, test_records)):
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"已写入 -> {path} ({len(recs)} 条)")

    manifest = {
        "seed": args.seed,
        "max_prompt_tokens": args.max_prompt_tokens,
        "tokenizer_model": str(resolved_model_dir.name) if resolved_model_dir is not None else None,
        "train_pool_count": len(train_records),
        "test_count": len(test_records),
        "train_test_overlap": 0,
        "train_pool_sources": dict(Counter(r["source"] for r in train_records)),
        "test_sources": dict(Counter(r["source"] for r in test_records)),
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
