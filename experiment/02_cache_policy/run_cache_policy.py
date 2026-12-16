"""专家缓存策略实验脚本（自包含单文件：读取 `data/routing_traces/` 路由轨迹 -> 模拟缓存策略 -> Tune 选参 & Test 评测 -> 生成 `result/cache_policy/` 结果与图表）。

对应开题报告第五章「已有研究积累」及 PPT 第 18 页「长短期衰减加权缓存策略」：
为每层每个专家维护保留分数：
    s_e = F_e + lam * S_e
    F_e = sum_{s < T} a_s * gamma_f^(T - s) * x_{s,e}   (短期项，半衰期 hf)
    S_e = sum_{s < T} a_s * gamma_s^(T - s) * x_{s,e}   (长期项，半衰期 hs)
其中 gamma = 0.5^(1 / h)；解码词元权重 a_s = 1，预填充词元权重 a_s = beta。

运行方法（在 `prefill_decode_routing/` 根目录下）：
1. 复现开题报告中的双模型完整实验（输出到 `result/cache_policy/`）：
   python experiment/02_cache_policy/run_cache_policy.py --benchmark

2. 针对单个模型或自定义参数网格单独运行：
   python experiment/02_cache_policy/run_cache_policy.py --model deepseek --split tune --out result/custom_tune
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "routing_traces"
RESULT_DIR = PROJECT_ROOT / "result" / "cache_policy"

# 两个实验模型的默认规格与 Tune 集选定的衰减参数 (hf, hs, lam, beta)
MODEL_CONFIGS = {
    "DeepSeek-V2-Lite-Chat": {
        "short_label": "DeepSeek",
        "dir_candidates": ("DeepSeek-V2-Lite", "DeepSeek-V2-Lite-Chat"),
        "capacities": [6, 12, 18, 24, 30],   # 1k ~ 5k (k=6)
        "tuned_decay": (2.0, 64.0, 0.3, 0.3),
    },
    "Qwen1.5-MoE-A2.7B-Chat": {
        "short_label": "Qwen",
        "dir_candidates": ("Qwen1.5-MoE-A2.7B-Chat", "Qwen1.5-MoE"),
        "capacities": [4, 8, 12, 16, 20],    # 1k ~ 5k (k=4)
        "tuned_decay": (2.0, 64.0, 3.0, 0.1),
    },
}

MODEL_ALIASES = {
    "deepseek": "DeepSeek-V2-Lite-Chat",
    "deepseek-v2-lite": "DeepSeek-V2-Lite-Chat",
    "deepseek-v2-lite-chat": "DeepSeek-V2-Lite-Chat",
    "qwen": "Qwen1.5-MoE-A2.7B-Chat",
    "qwen1.5-moe": "Qwen1.5-MoE-A2.7B-Chat",
    "qwen1.5-moe-a2.7b-chat": "Qwen1.5-MoE-A2.7B-Chat",
}

WINDOWS_DEFAULT = [5, 10, 20]


# ============================================================================
# 1. 轨迹目录解析与元数据读取
# ============================================================================

def resolve_trace_dir(target: str, setting: str = "greedy") -> Path:
    p = Path(target)
    if p.is_dir():
        return (p / setting).resolve() if (p / setting).is_dir() else p.resolve()
    key = MODEL_ALIASES.get(target.strip().lower(), target)
    if key in MODEL_CONFIGS:
        for folder in MODEL_CONFIGS[key]["dir_candidates"]:
            cand = DATA_DIR / folder / setting
            if cand.is_dir():
                return cand.resolve()
    raise FileNotFoundError(f"在 {DATA_DIR} 下未找到轨迹目录: {target} ({setting})")


def load_meta(trace_dir: Path) -> Dict[str, Dict]:
    meta: Dict[str, Dict] = {}
    for shard in sorted(trace_dir.glob("meta_shard*.jsonl")):
        with shard.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    meta[rec["id"]] = rec
    return meta


def list_split_paths(trace_dir: Path, split: str = "all", limit: int = 0) -> List[Path]:
    """按请求 ID 排序划分：偶数下标 500 条为 tune，奇数下标 500 条为固定留出 test。"""
    paths = sorted(p for p in trace_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if split == "tune":
        paths = paths[0::2]
    elif split == "test":
        paths = paths[1::2]
    return paths[:limit] if limit > 0 else paths


# ============================================================================
# 2. 缓存打分策略与单请求向量化模拟核心
# ============================================================================

def half_life_gamma(h: float) -> float:
    return 1.0 if math.isinf(h) else (0.5 ** (1.0 / h))


def decay_name(hf: float, hs: float, lam: float, beta: float) -> str:
    fmt = lambda v: "inf" if math.isinf(v) else f"{v:g}"
    return f"decay_hf{fmt(hf)}_hs{fmt(hs)}_lam{fmt(lam)}_beta{fmt(beta)}"


def policy_names(windows: Sequence[int], decays: Sequence[Tuple[float, float, float, float]]) -> List[str]:
    return ["prefill", "lru", "lfu"] + [f"window_{w}" for w in windows] + [decay_name(*d) for d in decays]


def expert_order(score: np.ndarray, last_use: np.ndarray, descending: bool = False) -> np.ndarray:
    """严格字典序：(保留分数, 最近使用位置, 专家编号)，不使用浮点微扰。"""
    score_b, last_b = np.broadcast_arrays(score, last_use)
    ids = np.broadcast_to(np.arange(score_b.shape[-1]), score_b.shape)
    return np.lexsort((ids, -last_b if descending else last_b, -score_b if descending else score_b))


def simulate_one_request(
    pre_idx: np.ndarray,
    dec_idx: np.ndarray,
    num_experts: int,
    capacities: Sequence[int],
    windows: Sequence[int],
    decays: Sequence[Tuple[float, float, float, float]],
) -> np.ndarray:
    """对单条请求同时模拟所有缓存策略与容量，返回命中次数 `int64 [n_policies, n_caps, L]`。"""
    L, P, k = pre_idx.shape
    T = dec_idx.shape[1]

    def to_onehot(idx: np.ndarray) -> np.ndarray:
        out = np.zeros(idx.shape[:2] + (num_experts,), dtype=bool)
        ng, lg = np.meshgrid(np.arange(idx.shape[0]), np.arange(idx.shape[1]), indexing="ij")
        out[ng[..., None], lg[..., None], idx] = True
        return out

    x_pre = to_onehot(np.transpose(pre_idx, (1, 0, 2)).astype(np.int64))  # [P, L, E]
    x_dec = to_onehot(np.transpose(dec_idx, (1, 0, 2)).astype(np.int64))  # [T, L, E]

    last_use = np.where(x_pre, np.arange(P)[:, None, None], -1).max(axis=0)
    pre_count = x_pre.sum(axis=0).astype(np.float64)
    history_count = pre_count.copy()
    win = (
        np.stack([x_pre[max(0, P - w):].sum(axis=0) for w in windows]).astype(np.float64)
        if windows else np.zeros((0, L, num_experts))
    )

    flat_pre = x_pre.reshape(P, -1).astype(np.float64)
    decayed_cache: Dict[float, np.ndarray] = {}

    def prefill_decayed(gamma: float) -> np.ndarray:
        if gamma not in decayed_cache:
            weights = gamma ** np.arange(P - 1, -1, -1, dtype=np.float64)
            decayed_cache[gamma] = (weights @ flat_pre).reshape(L, num_experts)
        return decayed_cache[gamma]

    g_fast = np.array([half_life_gamma(hf) if hf > 0 else 0.0 for hf, _, _, _ in decays])
    g_slow = np.array([half_life_gamma(hs) for _, hs, _, _ in decays])
    use_fast = np.array([hf > 0 for hf, _, _, _ in decays], dtype=np.float64)
    lam = np.array([d[2] for d in decays], dtype=np.float64)
    beta = np.array([d[3] for d in decays], dtype=np.float64)

    fast = (
        np.stack([b * prefill_decayed(g) * u for g, b, u in zip(g_fast, beta, use_fast)])
        if decays else np.zeros((0, L, num_experts))
    )
    slow = (
        np.stack([b * prefill_decayed(g) for g, b in zip(g_slow, beta)])
        if decays else np.zeros((0, L, num_experts))
    )
    gf, gs = g_fast[:, None, None], g_slow[:, None, None]
    uf, lm = use_fast[:, None, None], lam[:, None, None]

    def current_scores() -> np.ndarray:
        return np.concatenate([pre_count[None], last_use[None], history_count[None], win, uf * fast + lm * slow])

    # 解码起点：装入各策略下得分最高的 Top-C 个专家
    init_order = expert_order(current_scores(), last_use, descending=True)
    rank = np.empty_like(init_order)
    np.put_along_axis(rank, init_order, np.broadcast_to(np.arange(num_experts), init_order.shape), axis=-1)
    cache = rank[:, None] < np.array(capacities)[None, :, None, None]

    # 逐解码步统计命中并按最低分淘汰替换
    hits = np.zeros(cache.shape[:3], dtype=np.int64)
    for t in range(T):
        x = x_dec[t]
        hits += (cache & x).sum(axis=-1)
        if t == T - 1:
            break

        missed = (x & ~cache).sum(axis=-1)
        evict_order = expert_order(current_scores(), last_use, descending=False)[:, None]
        eligible = np.take_along_axis(cache & ~x, evict_order, axis=-1)
        victims_sorted = eligible & (np.cumsum(eligible, axis=-1) <= missed[..., None])
        victims = np.empty_like(cache)
        np.put_along_axis(victims, np.broadcast_to(evict_order, cache.shape), victims_sorted, axis=-1)
        cache = (cache & ~victims) | x

        pos = P + t
        history_count += x
        last_use[x] = pos
        for wi, w in enumerate(windows):
            leaving = pos - w
            if leaving >= 0:
                win[wi] -= x_pre[leaving] if leaving < P else x_dec[leaving - P]
            win[wi] += x
        fast = gf * fast + x
        slow = gs * slow + x

    return hits


def _worker(job):
    path, num_experts, caps, windows, decays = job
    with np.load(path) as z:
        return simulate_one_request(z["prefill_topk_idx"], z["decode_topk_idx"], num_experts, caps, windows, decays)


# ============================================================================
# 3. 数据集批量模拟、Tune 选参、Bootstrap 检验与绘图
# ============================================================================

def run_split_simulation(
    trace_dir: Path,
    split: str,
    capacities: Optional[List[int]],
    windows: List[int],
    decays: List[Tuple[float, float, float, float]],
    workers: int,
    limit: int = 0,
) -> Dict:
    meta = load_meta(trace_dir)
    paths = list_split_paths(trace_dir, split=split, limit=limit)
    E = next(int(m["num_experts"]) for m in meta.values() if "num_experts" in m)

    jobs, requests, layers_seen, top_k = [], [], None, None
    for p in paths:
        rid = p.stem
        if rid not in meta:
            continue
        with np.load(p) as z:
            layers = [int(x) for x in z["layers"]]
            pre, dec = z["prefill_topk_idx"], z["decode_topk_idx"]
        if dec.shape[1] == 0:
            continue
        layers_seen = layers_seen or layers
        top_k = top_k or int(dec.shape[2])
        requests.append({
            "id": rid,
            "category": meta[rid].get("category", "unknown"),
            "prompt_len": int(pre.shape[1]),
            "decode_steps": int(dec.shape[1]),
        })
        jobs.append(p)

    caps = sorted(set(capacities)) if capacities else [top_k * m for m in range(1, 6)]
    names = policy_names(windows, decays)
    print(f"[{trace_dir.parent.name} | {split}] {len(jobs)} 条请求, {len(names)} 种策略, 容量={caps}", flush=True)

    hits = np.zeros((len(jobs), len(names), len(caps), len(layers_seen) + 1), dtype=np.int64)
    den = np.zeros((len(jobs), len(layers_seen) + 1), dtype=np.int64)
    worker_args = [(p, E, caps, windows, decays) for p in jobs]

    def consume(it):
        for n, h in enumerate(it):
            hits[n, ..., :-1] = h
            hits[n, ..., -1] = h.sum(axis=-1)
            den[n, :-1] = requests[n]["decode_steps"] * top_k
            den[n, -1] = den[n, :-1].sum()

    if workers <= 1:
        consume(_worker(a) for a in worker_args)
    else:
        with Pool(workers) as pool:
            consume(pool.imap(_worker, worker_args, chunksize=4))

    return {"hits": hits, "den": den, "policies": names, "capacities": caps, "top_k": top_k, "requests_used": len(requests)}


def select_on_tune(sim_res: Dict, out_model_dir: Path, candidates: List[Tuple[float, float, float, float]], model_name: str, caps: List[int]):
    names = sim_res["policies"]
    rates = sim_res["hits"][..., -1] / sim_res["den"][:, None, None, -1]
    objectives = rates.mean(axis=(0, 2))
    decay_idx = [i for i, n in enumerate(names) if n.startswith("decay_")]
    win_idx = [i for i, n in enumerate(names) if n.startswith("window_")]
    di = max(decay_idx, key=lambda i: objectives[i])
    wi = max(win_idx, key=lambda i: objectives[i])
    chosen = candidates[decay_idx.index(di)]

    selection = {
        "model": model_name,
        "capacities": caps,
        "n_tune_requests": int(rates.shape[0]),
        "decay": ["inf" if math.isinf(v) else v for v in chosen],
        "decay_policy": names[di],
        "decay_tune_objective": float(objectives[di]),
        "window_policy": names[wi],
        "window_tune_objective": float(objectives[wi]),
    }
    out_model_dir.mkdir(parents=True, exist_ok=True)
    (out_model_dir / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_model_dir / "tune_ranking.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["policy", "objective", "selected_decay", "selected_window", *[f"C{c}_hit_mean" for c in caps]])
        for pi in sorted(range(len(names)), key=lambda i: (-objectives[i], i)):
            wr.writerow([names[pi], objectives[pi], pi == di, pi == wi, *rates[:, pi].mean(axis=0)])
    return chosen, selection


def compute_test_rows(sim_res: Dict, model_name: str, selection: Dict, seed: int, bootstrap_samples: int) -> List[Dict]:
    h, den, names, caps = sim_res["hits"][..., -1], sim_res["den"][:, -1], sim_res["policies"], sim_res["capacities"]
    top_k = sim_res["top_k"]
    rates = h / den[:, None, None]
    lru = rates[:, names.index("lru")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(den), size=(bootstrap_samples, len(den)))

    rows = []
    for pi, name in enumerate(names):
        for ci, c in enumerate(caps):
            r = rates[:, pi, ci]
            delta = r - lru[:, ci]
            low, high = np.quantile(r[idx].mean(axis=1), [0.025, 0.975])
            dlo, dhi = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
            rows.append({
                "model": model_name,
                "C": c,
                "cap_multiple": c / top_k,
                "policy": name,
                "selected_decay": name == selection["decay_policy"],
                "selected_window": name == selection["window_policy"],
                "n_requests": len(den),
                "hit_mean": float(r.mean()),
                "hit_pooled": float(h[:, pi, ci].sum() / den.sum()),
                "hit_std": float(r.std(ddof=1)),
                "hit_ci95_low": float(low),
                "hit_ci95_high": float(high),
                "delta_lru_pp": float(100.0 * delta.mean()),
                "delta_lru_ci95_low_pp": float(100.0 * dlo),
                "delta_lru_ci95_high_pp": float(100.0 * dhi),
            })
    return rows


def plot_figures(out_dir: Path, rows: List[Dict], selections: Dict[str, Dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安装 matplotlib，跳过重新绘图（CSV 指标已输出）。")
        return

    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    for ax, (model, cfg) in zip(axes, MODEL_CONFIGS.items()):
        caps = cfg["capacities"]
        sel = selections[model]
        for policy, label, color, marker in [
            ("prefill", "Prefill score", "#8c8c8c", "o"),
            ("lru", "LRU", "#3267a8", "s"),
            ("lfu", "LFU", "#482e13", "P"),
            ("window_5", "Window 5", "#aa4499", "v"),
            ("window_10", "Window 10", "#e58b2b", "^"),
            ("window_20", "Window 20", "#673eaa", "x"),
            (sel["decay_policy"], "Decay (tuned)", "#21896b", "D"),
        ]:
            pts = [next(r for r in rows if r["model"] == model and r["C"] == c and r["policy"] == policy) for c in caps]
            ax.plot(range(1, 6), [r["hit_mean"] * 100 for r in pts], label=label, color=color, marker=marker)
        ax.set(title=model.replace("-Chat", ""), xlabel="Cache capacity: experts (multiple of k)", ylabel="Test hit rate (%)")
        ax.set_xticks(range(1, 6), [f"{c}\n({m}k)" for m, c in enumerate(caps, 1)])
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(out_dir / "test_hit_rate.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.3, 4.0), constrained_layout=True)
    for offset, model in zip([-0.04, 0.04], MODEL_CONFIGS):
        pts = sorted([r for r in rows if r["model"] == model and r["selected_decay"]], key=lambda r: r["C"])
        means = np.array([r["delta_lru_pp"] for r in pts])
        lower = np.array([r["delta_lru_ci95_low_pp"] for r in pts])
        upper = np.array([r["delta_lru_ci95_high_pp"] for r in pts])
        ax.errorbar(np.arange(1, 6) + offset, means, yerr=np.stack([means - lower, upper - means]),
                    fmt="o-", capsize=4, label=model.replace("-Chat", ""))
    ax.axhline(0, color="#888888", linewidth=1)
    ax.set(xlabel="Cache capacity / k", ylabel="Decay minus LRU (percentage points)",
           title="Held-out test: paired request bootstrap 95% intervals", xticks=range(1, 6))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.savefig(out_dir / "test_decay_vs_lru.svg")
    plt.close(fig)


# ============================================================================
# 4. 命令行入口
# ============================================================================

def parse_floats(vals: Sequence[str]) -> List[float]:
    return [float("inf") if v == "inf" else float(v) for v in vals]


def main():
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", action="store_true", help="运行双模型完整 Tune -> Test 基准实验并输出至 result/cache_policy")
    ap.add_argument("--model", default="deepseek", help="单模型运行时的模型名 (deepseek / qwen 或轨迹目录)")
    ap.add_argument("--setting", default="greedy", help="采样目录: greedy | temp1 | recommended")
    ap.add_argument("--split", choices=["all", "tune", "test"], default="test")
    ap.add_argument("--capacities", type=int, nargs="+", help="每层缓存容量列表")
    ap.add_argument("--window", type=int, nargs="+", default=WINDOWS_DEFAULT)
    ap.add_argument("--hf", nargs="+", default=["1", "2", "4"])
    ap.add_argument("--hs", nargs="+", default=["64", "256", "inf"])
    ap.add_argument("--lam", nargs="+", default=["0.1", "0.3", "1"])
    ap.add_argument("--beta", nargs="+", default=["0.1", "0.3", "1"])
    ap.add_argument("--decay", nargs=4, action="append", metavar=("HF", "HS", "LAM", "BETA"))
    ap.add_argument("--out", default="", help="输出目录")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap-samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261118)
    args = ap.parse_args()

    if args.benchmark:
        out_dir = Path(args.out).resolve() if args.out else RESULT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        rows, selections = [], {}
        for model_name, cfg in MODEL_CONFIGS.items():
            trace_dir = resolve_trace_dir(model_name, setting=args.setting)
            caps = cfg["capacities"]
            cands = [cfg["tuned_decay"]]
            m_dir = out_dir / model_name
            tune_res = run_split_simulation(trace_dir, "tune", caps, WINDOWS_DEFAULT, cands, args.workers, args.limit)
            chosen, sel = select_on_tune(tune_res, m_dir, cands, model_name, caps)
            selections[model_name] = sel
            test_res = run_split_simulation(trace_dir, "test", caps, WINDOWS_DEFAULT, [chosen], args.workers, args.limit)
            rows.extend(compute_test_rows(test_res, model_name, sel, args.seed, args.bootstrap_samples))

        with (out_dir / "test_results.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        plot_figures(out_dir, rows, selections)
        print(f"完成双模型缓存实验 -> {out_dir}")
        return

    out_dir = Path(args.out).resolve() if args.out else (PROJECT_ROOT / "result" / "cache_single")
    trace_dir = resolve_trace_dir(args.model, setting=args.setting)
    decays = (
        [tuple(parse_floats(d)) for d in args.decay]
        if args.decay else list(itertools.product(parse_floats(args.hf), parse_floats(args.hs), parse_floats(args.lam), parse_floats(args.beta)))
    )
    sim_res = run_split_simulation(trace_dir, args.split, args.capacities, args.window, decays, args.workers, args.limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    rates = (sim_res["hits"][..., -1] / sim_res["den"][:, None, None, -1]).mean(axis=0)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["policy", *[f"C{c}_hit_mean" for c in sim_res["capacities"]]])
        for pi, name in enumerate(sim_res["policies"]):
            wr.writerow([name, *[f"{v:.6f}" for v in rates[pi]]])
    print(f"完成单次模拟 -> {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
