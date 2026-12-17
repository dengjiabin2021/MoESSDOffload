"""实验三（独立测试集评估）：在 400 条独立测试集 (test_set) 上评估已训练的轻量级预取 MLP 准确率。

输出两张论文级结果表（默认保存至 result/prefetch_predictor/<模型名>/）：
1. test_summary_<src_mode>.csv     ：逐层（全 26 层）测试集准确率汇总（含 P@1/P@2/P@3/P@6、R@6/R@12/R@18）
2. test_by_category_<src_mode>.csv ：按四大任务类别（chat / math / code / longdoc）汇总的全层平均测试准确率

前置步骤（在 A800 服务器上先采集 400 条测试集激活与路由轨迹）：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
    --model deepseek --split test_set

运行评估（约 1~2 分钟）：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/evaluation/eval_test.py \
    --model deepseek --layers all --tasks 1 2-4 --src-mode hybrid
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "prefetch_activations"
RESULT_ROOT = PROJECT_ROOT / "result" / "prefetch_predictor"

MODEL_ALIASES = {
    "deepseek": "DeepSeek-V2-Lite-Chat",
    "deepseek-v2-lite": "DeepSeek-V2-Lite-Chat",
    "deepseek-v2-lite-chat": "DeepSeek-V2-Lite-Chat",
    "qwen": "Qwen1.5-MoE-A2.7B-Chat",
    "qwen1.5-moe": "Qwen1.5-MoE-A2.7B-Chat",
    "qwen1.5-moe-a2.7b-chat": "Qwen1.5-MoE-A2.7B-Chat",
}

C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_BLUE = "\033[34m"


def parse_task(spec: str) -> Tuple[int, int, str]:
    s = spec.strip()
    if "-" in s:
        a_str, b_str = s.split("-", 1)
        a, b = int(a_str), int(b_str)
        if a < 1 or b < a:
            raise SystemExit(f"无效窗口任务参数: {spec}")
        tag = f"d{a}" if a == b else f"w{a}_{b}"
        return a, b, tag
    d = int(s)
    if d < 1:
        raise SystemExit(f"无效距离任务参数: {spec}")
    return d, d, f"d{d}"


def resolve_test_dir(model_arg: str, split: str) -> Tuple[str, Path]:
    key = MODEL_ALIASES.get(model_arg.strip().lower(), model_arg.strip())
    cand = DATA_ROOT / key / split
    if cand.is_dir():
        return key, cand
    raw = Path(model_arg)
    if (raw / split).is_dir():
        return raw.name, (raw / split).resolve()
    if raw.is_dir():
        return raw.parent.name, raw.resolve()
    raise SystemExit(
        f"未找到测试集数据目录: {cand}\n"
        f"请先采集测试集: python experiment/03_prefetch_predictor/data_collection/collect_activations.py "
        f"--model {model_arg} --split {split}"
    )


def load_meta(data_dir: Path) -> Dict[str, Dict]:
    meta: Dict[str, Dict] = {}
    for shard in sorted(data_dir.glob("meta_shard*.jsonl")):
        with shard.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    meta[rec["id"]] = rec
    return meta


def infer_category(stem: str, meta: Dict[str, Dict]) -> str:
    if stem in meta and "category" in meta[stem]:
        return str(meta[stem]["category"])
    parts = stem.split("-")
    if parts[0] == "test" and len(parts) >= 2:
        return parts[1]
    return parts[0]


def inspect_first_trace(npz_path: Path) -> Tuple[List[int], int, int, int]:
    with np.load(npz_path) as z:
        layers = [int(x) for x in z["layers"]]
        D = int(z["hidden_states"].shape[2])
        E = int(z["router_logits"].shape[2])
        k = int(z["decode_topk_idx"].shape[2])
    return layers, D, E, k


def load_layer_pair_with_cats(
    paths: Sequence[Path],
    meta: Dict[str, Dict],
    src_layer_pos: int,
    tgt_layer_pos: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int, str]], np.ndarray]:
    src_h_list, src_z_list, tgt_z_list, topk_list = [], [], [], []
    spans: List[Tuple[int, int, int, str]] = []
    offset = 0
    for p in paths:
        with np.load(p) as z:
            sh = z["hidden_states"][src_layer_pos]
            sz = z["router_logits"][src_layer_pos]
            tz = sz if src_layer_pos == tgt_layer_pos else z["router_logits"][tgt_layer_pos]
            dec_idx = z["decode_topk_idx"][tgt_layer_pos]
            p_tail = int(z["prefill_tail_len"])
            T = int(dec_idx.shape[0])
        if T == 0:
            continue
        cat = infer_category(p.stem, meta)
        src_h_list.append(sh)
        src_z_list.append(sz)
        tgt_z_list.append(tz)
        topk_list.append(dec_idx)
        spans.append((offset, p_tail, T, cat))
        offset += sh.shape[0]

    src_h = np.concatenate(src_h_list, axis=0)
    src_z = np.concatenate(src_z_list, axis=0)
    tgt_z = src_z if src_layer_pos == tgt_layer_pos else np.concatenate(tgt_z_list, axis=0)
    tgt_topk = np.concatenate(topk_list, axis=0)
    return src_h, src_z, tgt_z, spans, tgt_topk


def build_task_indices_with_cats(
    spans: Sequence[Tuple[int, int, int, str]],
    d_min: int,
    d_max: int,
    cat_to_id: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_list, tgt_seq_list, tgt_dec_list, cat_list = [], [], [], []
    dec_offset = 0
    win_len = d_max - d_min + 1
    for seq_offset, p_tail, T, cat in spans:
        cid = cat_to_id[cat]
        if T >= win_len:
            for t_start in range(0, T - win_len + 1):
                rel_tgt_start = p_tail + t_start
                rel_obs = rel_tgt_start - d_min
                if rel_obs >= 0:
                    obs_list.append(seq_offset + rel_obs)
                    tgt_seq_list.append(seq_offset + rel_tgt_start)
                    tgt_dec_list.append(dec_offset + t_start)
                    cat_list.append(cid)
        dec_offset += T

    return (
        np.array(obs_list, dtype=np.int64),
        np.array(tgt_seq_list, dtype=np.int64),
        np.array(tgt_dec_list, dtype=np.int64),
        np.array(cat_list, dtype=np.int64),
    )


class PrefetchMLP(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, mlp_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size + num_experts, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_experts),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, z], dim=-1))


def build_window_multihot(
    topk_seq: torch.Tensor,
    dec_start: torch.Tensor,
    win_len: int,
    num_experts: int,
) -> torch.Tensor:
    mask = torch.zeros((dec_start.shape[0], num_experts), dtype=torch.float32, device=topk_seq.device)
    for step in range(win_len):
        mask.scatter_(1, topk_seq[dec_start + step].long(), 1.0)
    return mask


def compute_loss(
    pred_logits: torch.Tensor,
    target_multihot: torch.Tensor,
    pos_weight: torch.Tensor,
    target_logits: Optional[torch.Tensor] = None,
    bce_weight: float = 1.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(pred_logits, target_multihot, pos_weight=pos_weight)
    if target_logits is None:
        return bce
    log_p = F.log_softmax(pred_logits, dim=-1)
    q = F.softmax(target_logits, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean")
    return kl + bce_weight * bce


@torch.no_grad()
def evaluate_with_categories(
    model: nn.Module,
    te_h: torch.Tensor,
    te_z: torch.Tensor,
    te_tgt_z: torch.Tensor,
    te_topk: torch.Tensor,
    obs_idx: torch.Tensor,
    tgt_seq_idx: torch.Tensor,
    tgt_dec_idx: torch.Tensor,
    cat_ids: torch.Tensor,
    id_to_cat: List[str],
    d_min: int,
    d_max: int,
    k: int,
    pos_weight: torch.Tensor,
    batch_size: int,
    bce_weight: float,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    model.eval()
    n = obs_idx.shape[0]
    E = te_z.shape[-1]
    win_len = d_max - d_min + 1
    is_single = (win_len == 1)

    prec_ks = (1, 2, 3, k)
    recall_ks = (k, 2 * k, 3 * k)
    max_b = max(max(prec_ks), max(recall_ks))

    # 整体与分类别累计器
    total_loss = 0.0
    buckets = ["ALL"] + list(id_to_cat)
    counts = {c: 0 for c in buckets}
    active = {c: 0 for c in buckets}
    p_hits = {c: {b: 0 for b in prec_ks} for c in buckets}
    r_hits = {c: {b: 0 for b in recall_ks} for c in buckets}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_obs = obs_idx[start:end]
        b_tseq = tgt_seq_idx[start:end]
        b_tdec = tgt_dec_idx[start:end]
        b_cat = cat_ids[start:end]

        h_in = te_h[b_obs].float()
        z_in = te_z[b_obs].float()
        tgt_mh = build_window_multihot(te_topk, b_tdec, win_len, E)
        tgt_z = te_tgt_z[b_tseq].float() if is_single else None

        pred = model(h_in, z_in)
        loss = compute_loss(pred, tgt_mh, pos_weight=pos_weight, target_logits=tgt_z, bce_weight=bce_weight)
        total_loss += float(loss.item()) * (end - start)

        pred_top = torch.topk(pred, k=max_b, dim=-1).indices
        hit_flags = tgt_mh.gather(1, pred_top)        # [B, max_b]
        row_active = tgt_mh.sum(dim=-1)               # [B]

        # 汇总整体 ALL
        counts["ALL"] += (end - start)
        active["ALL"] += int(row_active.sum().item())
        for b in prec_ks:
            p_hits["ALL"][b] += int(hit_flags[:, :b].sum().item())
        for b in recall_ks:
            r_hits["ALL"][b] += int(hit_flags[:, :b].sum().item())

        # 按类别汇总
        for cid, cname in enumerate(id_to_cat):
            m = (b_cat == cid)
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            counts[cname] += cnt
            active[cname] += int(row_active[m].sum().item())
            hf_c = hit_flags[m]
            for b in prec_ks:
                p_hits[cname][b] += int(hf_c[:, :b].sum().item())
            for b in recall_ks:
                r_hits[cname][b] += int(hf_c[:, :b].sum().item())

    def summarize(cname: str) -> Dict[str, float]:
        cnt = max(counts[cname], 1)
        act = max(active[cname], 1)
        return {
            "n_tokens": counts[cname],
            "avg_active": active[cname] / cnt,
            "p1": p_hits[cname][1] / (cnt * 1),
            "p2": p_hits[cname][2] / (cnt * 2),
            "p3": p_hits[cname][3] / (cnt * 3),
            "pk": p_hits[cname][k] / (cnt * k),
            "r1k": r_hits[cname][k] / act,
            "r2k": r_hits[cname][2 * k] / act,
            "r3k": r_hits[cname][3 * k] / act,
        }

    overall = summarize("ALL")
    overall["test_loss"] = total_loss / max(n, 1)
    by_cat = {cname: summarize(cname) for cname in id_to_cat}
    return overall, by_cat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型简称 (deepseek | qwen) 或数据目录名")
    ap.add_argument("--split", default="test_set", help="测试数据子目录名（默认 test_set）")
    ap.add_argument("--layers", nargs="+", default=["all"], help="要评估的层号列表或 all（默认 all）")
    ap.add_argument("--src-mode", choices=["hybrid", "same", "prev"], default="hybrid")
    ap.add_argument("--tasks", nargs="+", default=["1", "2-4"], help="任务跨度列表（默认 1 和 2-4）")
    ap.add_argument("--ckpt-dir", default="", help="权重目录（默认 result/prefetch_predictor/<模型名>/checkpoints_<src_mode>）")
    ap.add_argument("--out", default="", help="结果输出目录（默认 result/prefetch_predictor/<模型名>）")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name, test_dir = resolve_test_dir(args.model, args.split)
    npz_paths = sorted(p for p in test_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not npz_paths:
        raise SystemExit(f"测试集目录为空: {test_dir}")

    meta = load_meta(test_dir)
    all_layers, D, E, k = inspect_first_trace(npz_paths[0])

    if len(args.layers) == 1 and args.layers[0].lower() == "all":
        target_layers = list(all_layers)
    else:
        target_layers = [int(x) for x in args.layers]
        for lv in target_layers:
            if lv not in all_layers:
                raise SystemExit(f"层号 {lv} 不在该模型的 MoE 层列表中: {all_layers}")

    parsed_tasks = [parse_task(s) for s in args.tasks]
    out_dir = Path(args.out) if args.out else (RESULT_ROOT / model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out_dir / f"checkpoints_{args.src_mode}")
    if not ckpt_dir.is_dir():
        raise SystemExit(f"未找到权重目录: {ckpt_dir}")

    # 统计测试集请求类别分布
    cat_counts: Dict[str, int] = defaultdict(int)
    for p in npz_paths:
        cat_counts[infer_category(p.stem, meta)] += 1
    id_to_cat = sorted(cat_counts.keys())
    cat_to_id = {c: i for i, c in enumerate(id_to_cat)}

    print(f"\n{C_BOLD}{C_BLUE}{'=' * 116}{C_RESET}")
    print(f"{C_BOLD}  MoE 长短程预取 MLP 独立测试集评估  |  模型: {model_name}{C_RESET}")
    print(f"{C_BLUE}{'=' * 116}{C_RESET}")
    print(f"  设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  测试集: {test_dir} (共 {len(npz_paths)} 条请求 | 类别分布: {dict(sorted(cat_counts.items()))})")
    print(f"  权重源: {ckpt_dir} | src_mode={args.src_mode} | 层数: {len(target_layers)} | 任务: {args.tasks}")
    print(f"{C_BLUE}{'-' * 116}{C_RESET}\n")

    summary_rows: List[Dict] = []
    # 按 (task_disp, cat) 收集每层指标，最后跨层取平均
    cat_layer_records: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)

    t0 = time.monotonic()
    for idx_i, tgt_layer_id in enumerate(target_layers, 1):
        tgt_pos = all_layers.index(tgt_layer_id)
        if args.src_mode == "same":
            src_pos = tgt_pos
        elif args.src_mode == "hybrid":
            src_pos = (len(all_layers) - 1) if tgt_pos == 0 else tgt_pos
        else:
            src_pos = (tgt_pos - 1) % len(all_layers)
        src_layer_id = all_layers[src_pos]
        pair_tag = f"L{src_layer_id:02d}->L{tgt_layer_id:02d}"

        te_h_np, te_z_np, te_tz_np, te_spans, te_topk_np = load_layer_pair_with_cats(
            npz_paths, meta, src_pos, tgt_pos
        )
        te_h = torch.from_numpy(te_h_np).to(device)
        te_z = torch.from_numpy(te_z_np).to(device)
        te_tz = te_z if src_pos == tgt_pos else torch.from_numpy(te_tz_np).to(device)
        te_topk = torch.from_numpy(te_topk_np).to(device)

        for d_min, d_max, task_tag in parsed_tasks:
            win_len = d_max - d_min + 1
            task_disp = f"t+{d_min}" if win_len == 1 else f"[t+{d_min}, t+{d_max}]"
            ckpt_path = ckpt_dir / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_{task_tag}.pt"
            if not ckpt_path.is_file():
                raise SystemExit(f"缺少权重文件: {ckpt_path}")

            ckpt = torch.load(ckpt_path, map_location=device)
            net = PrefetchMLP(
                hidden_size=int(ckpt["hidden_size"]),
                num_experts=int(ckpt["num_experts"]),
                mlp_dim=int(ckpt["mlp_dim"]),
                dropout=float(ckpt.get("dropout", 0.2)),
            ).to(device)
            net.load_state_dict(ckpt["state_dict"])

            te_obs, te_tseq, te_tdec, te_cats = build_task_indices_with_cats(te_spans, d_min, d_max, cat_to_id)
            te_obs_t = torch.from_numpy(te_obs).to(device)
            te_tseq_t = torch.from_numpy(te_tseq).to(device)
            te_tdec_t = torch.from_numpy(te_tdec).to(device)
            te_cats_t = torch.from_numpy(te_cats).to(device)

            sample_dec = te_tdec_t[: min(8192, te_tdec_t.shape[0])]
            avg_pos = float(build_window_multihot(te_topk, sample_dec, win_len, E).sum(dim=-1).mean().item())
            pos_w = torch.tensor((E - avg_pos) / max(avg_pos, 1.0), device=device, dtype=torch.float32)

            overall, by_cat = evaluate_with_categories(
                net, te_h, te_z, te_tz, te_topk,
                te_obs_t, te_tseq_t, te_tdec_t, te_cats_t, id_to_cat,
                d_min=d_min, d_max=d_max, k=k, pos_weight=pos_w,
                batch_size=args.batch_size, bce_weight=args.bce_weight,
            )

            summary_rows.append({
                "src_layer": src_layer_id,
                "tgt_layer": tgt_layer_id,
                "task": task_disp,
                "n_tokens": overall["n_tokens"],
                "avg_active": round(overall["avg_active"], 2),
                "test_loss": round(overall["test_loss"], 5),
                "P@1": round(overall["p1"], 5),
                "P@2": round(overall["p2"], 5),
                "P@3": round(overall["p3"], 5),
                f"P@{k}": round(overall["pk"], 5),
                f"R@{k}": round(overall["r1k"], 5),
                f"R@{2*k}": round(overall["r2k"], 5),
                f"R@{3*k}": round(overall["r3k"], 5),
            })
            cat_layer_records[(task_disp, "ALL")].append(overall)
            for cname in id_to_cat:
                cat_layer_records[(task_disp, cname)].append(by_cat[cname])

        del te_h, te_z, te_tz, te_topk
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(
            f"  [{idx_i:02d}/{len(target_layers):02d}] {pair_tag} 评估完成 "
            f"(累计 {time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    # 1) 保存并打印逐层测试汇总表
    csv_path = out_dir / f"test_summary_{args.src_mode}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)

    print(f"\n{C_BOLD}{C_BLUE}{'=' * 116}{C_RESET}")
    print(f"{C_BOLD}  独立测试集逐层结果汇总 ({model_name} | {len(npz_paths)} 条请求 | src_mode={args.src_mode}){C_RESET}")
    print(f"{C_BLUE}{'-' * 116}{C_RESET}")
    print(
        f"  {'源->目标':>8} | {'预测目标':>10} | {'均活跃':>6} | {'TestLoss':>8} | "
        f"{'P@1':>7} | {'P@2':>7} | {'P@3':>7} | {f'P@{k}':>7} | {f'R@{k}':>7} | {f'R@{2*k}':>7} | {f'R@{3*k}':>7}"
    )
    print(f"  {'-' * 112}")
    for r in summary_rows:
        pair = f"L{r['src_layer']:02d}->L{r['tgt_layer']:02d}"
        print(
            f"  {pair:>8} | {r['task']:>10} | {r['avg_active']:>6.1f} | {r['test_loss']:>8.4f} | "
            f"{r['P@1']:>6.2%} | {r['P@2']:>6.2%} | {r['P@3']:>6.2%} | {r[f'P@{k}']:>6.2%} | "
            f"{r[f'R@{k}']:>6.2%} | {r[f'R@{2*k}']:>6.2%} | {r[f'R@{3*k}']:>6.2%}"
        )

    seen_tasks = []
    for r in summary_rows:
        if r["task"] not in seen_tasks:
            seen_tasks.append(r["task"])

    if len(target_layers) > 1:
        print(f"  {'-' * 112}")
        for tname in seen_tasks:
            grp = [r for r in summary_rows if r["task"] == tname]
            print(
                f"  {C_BOLD}{'AVG':>8}{C_RESET} | {tname:>10} | "
                f"{sum(r['avg_active'] for r in grp)/len(grp):>6.1f} | "
                f"{sum(r['test_loss'] for r in grp)/len(grp):>8.4f} | "
                f"{C_GREEN}{sum(r['P@1'] for r in grp)/len(grp):>6.2%}{C_RESET} | "
                f"{sum(r['P@2'] for r in grp)/len(grp):>6.2%} | "
                f"{C_GREEN}{sum(r['P@3'] for r in grp)/len(grp):>6.2%}{C_RESET} | "
                f"{sum(r[f'P@{k}'] for r in grp)/len(grp):>6.2%} | "
                f"{sum(r[f'R@{k}'] for r in grp)/len(grp):>6.2%} | "
                f"{sum(r[f'R@{2*k}'] for r in grp)/len(grp):>6.2%} | "
                f"{sum(r[f'R@{3*k}'] for r in grp)/len(grp):>6.2%}"
            )
    print(f"{C_BLUE}{'=' * 116}{C_RESET}")

    # 2) 保存并打印按四大任务类别统计的全层平均测试准确率
    cat_rows: List[Dict] = []
    for tname in seen_tasks:
        for cname in id_to_cat + ["ALL"]:
            recs = cat_layer_records[(tname, cname)]
            m = len(recs)
            cat_rows.append({
                "task": tname,
                "category": cname,
                "n_tokens": recs[0]["n_tokens"],
                "avg_active": round(sum(x["avg_active"] for x in recs) / m, 2),
                "P@1": round(sum(x["p1"] for x in recs) / m, 5),
                "P@2": round(sum(x["p2"] for x in recs) / m, 5),
                "P@3": round(sum(x["p3"] for x in recs) / m, 5),
                f"P@{k}": round(sum(x["pk"] for x in recs) / m, 5),
                f"R@{k}": round(sum(x["r1k"] for x in recs) / m, 5),
                f"R@{2*k}": round(sum(x["r2k"] for x in recs) / m, 5),
                f"R@{3*k}": round(sum(x["r3k"] for x in recs) / m, 5),
            })

    cat_csv_path = out_dir / f"test_by_category_{args.src_mode}.csv"
    with cat_csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
        wr.writeheader()
        wr.writerows(cat_rows)

    print(f"\n{C_BOLD}{C_BLUE}{'=' * 108}{C_RESET}")
    print(f"{C_BOLD}  独立测试集按任务类别汇总 (全 {len(target_layers)} 层平均){C_RESET}")
    print(f"{C_BLUE}{'-' * 108}{C_RESET}")
    print(
        f"  {'预测目标':>10} | {'类别':>8} | {'Tokens':>7} | {'均活跃':>6} | "
        f"{'P@1':>7} | {'P@2':>7} | {'P@3':>7} | {f'P@{k}':>7} | {f'R@{2*k}':>7} | {f'R@{3*k}':>7}"
    )
    print(f"  {'-' * 104}")
    for r in cat_rows:
        print(
            f"  {r['task']:>10} | {r['category']:>8} | {r['n_tokens']:>7,} | {r['avg_active']:>6.1f} | "
            f"{r['P@1']:>6.2%} | {r['P@2']:>6.2%} | {r['P@3']:>6.2%} | {r[f'P@{k}']:>6.2%} | "
            f"{r[f'R@{2*k}']:>6.2%} | {r[f'R@{3*k}']:>6.2%}"
        )
    print(f"{C_BLUE}{'=' * 108}{C_RESET}")
    print(f"  逐层测试表已保存 -> {csv_path}")
    print(f"  分类别测试表已保存 -> {cat_csv_path}\n")


if __name__ == "__main__":
    main()
