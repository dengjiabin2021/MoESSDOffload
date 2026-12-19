"""实验三（长程预取方案消融训练脚本 —— 独立新建，绝不覆盖原 train_mlp.py 及任何已有权重/结果）：

在相同数据划分（1200 Train / 300 Val）与相同超参数下，训练两类长程预取新方案：
- 方案 1（独立单步预测头）：分别独立训练单步 `d=2`、`d=3`、`d=4` 三个预测头（每个参数量 ~557.9K），
  既可单独评估各步距离衰减，也可在评估阶段将 3 个独立头合成为 `[t+2, t+4]` 窗口预测；
- 方案 2（共享骨干分步多头 `ms234`）：1 个共享 256 维骨干同时输出 `t+2, t+3, t+4` 三步 logits `[B, 3, E]`
  （参数量 ~590.8K）。

防覆盖隔离设计：
- 所有产物存放在独立子目录 `result/prefetch_predictor/<模型名>/longrange_schemes_<src_mode>/`；
- 各方案权重分别独立存放于 `checkpoints_d2/`、`checkpoints_d3/`、`checkpoints_d4/`、`checkpoints_ms234/`；
- 各方案验证集 CSV 按 `(src_layer, tgt_layer)` 增量合并更新（多次分批跑不同层也不会覆盖已有层记录）。

用法示例（在项目根目录下执行）：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_longrange_schemes.py \
    --model deepseek --layers 1 13 26 --src-mode hybrid
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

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
C_YELLOW = "\033[33m"
C_BLUE = "\033[34m"


def resolve_data_dir(model_arg: str) -> Tuple[str, Path]:
    key = MODEL_ALIASES.get(model_arg.strip().lower(), model_arg.strip())
    cand = DATA_ROOT / key / "train_pool"
    if cand.is_dir():
        return key, cand
    raw = Path(model_arg)
    if (raw / "train_pool").is_dir():
        return raw.name, (raw / "train_pool").resolve()
    if raw.is_dir():
        return raw.parent.name, raw.resolve()
    raise SystemExit(f"未找到激活数据目录: {cand}")


def load_meta(train_pool_dir: Path) -> Dict[str, Dict]:
    meta: Dict[str, Dict] = {}
    for shard in sorted(train_pool_dir.glob("meta_shard*.jsonl")):
        with shard.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    meta[rec["id"]] = rec
    return meta


def stratified_split(
    npz_paths: List[Path],
    meta: Dict[str, Dict],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    by_cat: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(npz_paths):
        cat = meta.get(p.stem, {}).get("category", p.stem.split("-")[0])
        by_cat[cat].append(p)

    rng = random.Random(seed)
    train_paths, val_paths = [], []
    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_paths.extend(items[:n_val])
        train_paths.extend(items[n_val:])
    return sorted(train_paths), sorted(val_paths)


def inspect_first_trace(npz_path: Path) -> Tuple[List[int], int, int, int]:
    with np.load(npz_path) as z:
        layers = [int(x) for x in z["layers"]]
        D = int(z["hidden_states"].shape[2])
        E = int(z["router_logits"].shape[2])
        k = int(z["decode_topk_idx"].shape[2])
    return layers, D, E, k


def load_layer_pair_sequences(
    paths: Sequence[Path],
    src_layer_pos: int,
    tgt_layer_pos: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]], np.ndarray]:
    src_h_list, src_z_list, tgt_z_list, topk_list = [], [], [], []
    spans: List[Tuple[int, int, int]] = []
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
        src_h_list.append(sh)
        src_z_list.append(sz)
        tgt_z_list.append(tz)
        topk_list.append(dec_idx)
        spans.append((offset, p_tail, T))
        offset += sh.shape[0]

    src_h = np.concatenate(src_h_list, axis=0)
    src_z = np.concatenate(src_z_list, axis=0)
    tgt_z = src_z if src_layer_pos == tgt_layer_pos else np.concatenate(tgt_z_list, axis=0)
    tgt_topk = np.concatenate(topk_list, axis=0)
    return src_h, src_z, tgt_z, spans, tgt_topk


def build_task_indices(
    spans: Sequence[Tuple[int, int, int]],
    d_min: int,
    d_max: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_list, tgt_seq_list, tgt_dec_list = [], [], []
    dec_offset = 0
    win_len = d_max - d_min + 1
    for seq_offset, p_tail, T in spans:
        if T >= win_len:
            for t_start in range(0, T - win_len + 1):
                rel_tgt_start = p_tail + t_start
                rel_obs = rel_tgt_start - d_min
                if rel_obs >= 0:
                    obs_list.append(seq_offset + rel_obs)
                    tgt_seq_list.append(seq_offset + rel_tgt_start)
                    tgt_dec_list.append(dec_offset + t_start)
        dec_offset += T

    return (
        np.array(obs_list, dtype=np.int64),
        np.array(tgt_seq_list, dtype=np.int64),
        np.array(tgt_dec_list, dtype=np.int64),
    )


class SingleStepPrefetchMLP(nn.Module):
    """方案 1：独立单步预测器（分别用于 d=2, d=3, d=4，每个参数量 ~557.9K）。"""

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


class MultiStepPrefetchMLP(nn.Module):
    """方案 2：共享骨干、同时预测未来 S 个单步（t+2, t+3, t+4）的分步多头预测器，输出 [B, S, E]。"""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        num_steps: int = 3,
        mlp_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_steps = num_steps
        self.backbone = nn.Sequential(
            nn.Linear(hidden_size + num_experts, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(mlp_dim, num_steps * num_experts)

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(torch.cat([h, z], dim=-1))
        return self.head(feat).view(-1, self.num_steps, self.num_experts)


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


def single_step_loss(
    pred_logits: torch.Tensor,
    target_multihot: torch.Tensor,
    target_logits: torch.Tensor,
    pos_weight: torch.Tensor,
    bce_weight: float = 1.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(pred_logits, target_multihot, pos_weight=pos_weight)
    log_p = F.log_softmax(pred_logits, dim=-1)
    q = F.softmax(target_logits, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean")
    return kl + bce_weight * bce


def combine_multistep_to_window_score(step_logits: torch.Tensor, log_pos_weight: float) -> torch.Tensor:
    return F.softplus(step_logits - log_pos_weight).sum(dim=1)


@torch.no_grad()
def evaluate_single_step(
    model: nn.Module,
    val_h: torch.Tensor,
    val_z: torch.Tensor,
    val_tgt_z: torch.Tensor,
    val_topk: torch.Tensor,
    obs_idx: torch.Tensor,
    tgt_seq_idx: torch.Tensor,
    tgt_dec_idx: torch.Tensor,
    k: int,
    pos_weight: torch.Tensor,
    batch_size: int,
    bce_weight: float,
) -> Dict[str, float]:
    model.eval()
    n = obs_idx.shape[0]
    E = val_z.shape[-1]
    total_loss = 0.0
    prec_ks = (1, 2, 3, k)
    recall_ks = (k, 2 * k, 3 * k)
    prec_hits = {b: 0 for b in prec_ks}
    recall_hits = {b: 0 for b in recall_ks}
    total_active = 0
    max_b = max(max(prec_ks), max(recall_ks))

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_obs = obs_idx[start:end]
        b_tseq = tgt_seq_idx[start:end]
        b_tdec = tgt_dec_idx[start:end]

        h_in = val_h[b_obs].float()
        z_in = val_z[b_obs].float()
        tgt_mh = build_window_multihot(val_topk, b_tdec, 1, E)
        tgt_z = val_tgt_z[b_tseq].float()

        pred = model(h_in, z_in)
        loss = single_step_loss(pred, tgt_mh, tgt_z, pos_weight=pos_weight, bce_weight=bce_weight)
        total_loss += float(loss.item()) * (end - start)

        pred_top = torch.topk(pred, k=max_b, dim=-1).indices
        hit_flags = tgt_mh.gather(1, pred_top)
        for b in prec_ks:
            prec_hits[b] += int(hit_flags[:, :b].sum().item())
        for b in recall_ks:
            recall_hits[b] += int(hit_flags[:, :b].sum().item())
        total_active += int(tgt_mh.sum().item())

    return {
        "val_loss": total_loss / n,
        "p1": prec_hits[1] / (n * 1),
        "p2": prec_hits[2] / (n * 2),
        "p3": prec_hits[3] / (n * 3),
        "pk": prec_hits[k] / (n * k),
        "r1k": recall_hits[k] / max(total_active, 1),
        "r2k": recall_hits[2 * k] / max(total_active, 1),
        "r3k": recall_hits[3 * k] / max(total_active, 1),
        "avg_active": total_active / n,
    }


@torch.no_grad()
def evaluate_multistep_234(
    model: MultiStepPrefetchMLP,
    val_h: torch.Tensor,
    val_z: torch.Tensor,
    val_tgt_z: torch.Tensor,
    val_topk: torch.Tensor,
    obs_idx: torch.Tensor,
    tgt_seq_idx: torch.Tensor,
    tgt_dec_idx: torch.Tensor,
    k: int,
    pos_weight: torch.Tensor,
    batch_size: int,
    bce_weight: float,
) -> Dict[str, float]:
    model.eval()
    n = obs_idx.shape[0]
    E = val_z.shape[-1]
    num_steps = model.num_steps
    log_pw = math.log(float(pos_weight.item()))

    total_loss = 0.0
    prec_ks = (1, 2, 3, k)
    recall_ks = (k, 2 * k, 3 * k)
    prec_hits = {b: 0 for b in prec_ks}
    recall_hits = {b: 0 for b in recall_ks}
    total_active = 0
    max_b = max(max(prec_ks), max(recall_ks))

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_obs = obs_idx[start:end]
        b_tseq = tgt_seq_idx[start:end]
        b_tdec = tgt_dec_idx[start:end]

        h_in = val_h[b_obs].float()
        z_in = val_z[b_obs].float()
        step_logits = model(h_in, z_in)

        step_loss = 0.0
        for s in range(num_steps):
            mh_s = build_window_multihot(val_topk, b_tdec + s, 1, E)
            tz_s = val_tgt_z[b_tseq + s].float()
            step_loss = step_loss + single_step_loss(
                step_logits[:, s, :], mh_s, tz_s, pos_weight=pos_weight, bce_weight=bce_weight
            )
        loss = step_loss / num_steps
        total_loss += float(loss.item()) * (end - start)

        win_score = combine_multistep_to_window_score(step_logits, log_pw)
        win_mh = build_window_multihot(val_topk, b_tdec, num_steps, E)

        pred_top = torch.topk(win_score, k=max_b, dim=-1).indices
        hit_flags = win_mh.gather(1, pred_top)
        for b in prec_ks:
            prec_hits[b] += int(hit_flags[:, :b].sum().item())
        for b in recall_ks:
            recall_hits[b] += int(hit_flags[:, :b].sum().item())
        total_active += int(win_mh.sum().item())

    return {
        "val_loss": total_loss / n,
        "p1": prec_hits[1] / (n * 1),
        "p2": prec_hits[2] / (n * 2),
        "p3": prec_hits[3] / (n * 3),
        "pk": prec_hits[k] / (n * k),
        "r1k": recall_hits[k] / max(total_active, 1),
        "r2k": recall_hits[2 * k] / max(total_active, 1),
        "r3k": recall_hits[3 * k] / max(total_active, 1),
        "avg_active": total_active / n,
    }


def render_epoch_bar(
    epoch: int,
    epochs: int,
    train_loss: float,
    metrics: Dict[str, float],
    k: int,
    elapsed: float,
    is_best: bool,
    tty: bool,
) -> None:
    frac = epoch / epochs
    filled = int(18 * frac)
    bar = f"{'█' * filled}{'░' * (18 - filled)}"
    star = f" {C_YELLOW}★{C_RESET}" if is_best else ""
    line = (
        f"  Ep {epoch:02d}/{epochs:02d} [{C_CYAN}{bar}{C_RESET}] | "
        f"tr={train_loss:.4f} va={metrics['val_loss']:.4f} | "
        f"P@1={C_GREEN}{metrics['p1']:5.2%}{C_RESET} "
        f"P@3={C_GREEN}{metrics['p3']:5.2%}{C_RESET} "
        f"P@{k}={metrics['pk']:5.2%} R@{2*k}={metrics['r2k']:5.2%} | "
        f"{elapsed:.1f}s{star}"
    )
    if tty:
        print("\r" + line + "\033[K", end="" if epoch < epochs else "\n", flush=True)
    else:
        print(line, flush=True)


def upsert_csv(csv_path: Path, new_rows: List[Dict]) -> None:
    """按 (src_layer, tgt_layer, scheme) 合并更新 CSV，防止后续分批训练其他层时覆盖旧记录。"""
    if not new_rows:
        return
    fieldnames = list(new_rows[0].keys())
    merged: Dict[Tuple[str, str, str], Dict] = {}
    if csv_path.is_file():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (str(row["src_layer"]), str(row["tgt_layer"]), str(row["scheme"]))
                merged[key] = row
    for row in new_rows:
        key = (str(row["src_layer"]), str(row["tgt_layer"]), str(row["scheme"]))
        merged[key] = {k: row[k] for k in fieldnames}

    ordered = sorted(merged.values(), key=lambda r: (int(r["tgt_layer"]), str(r["scheme"])))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型简称 (deepseek | qwen) 或数据目录名")
    ap.add_argument("--layers", nargs="+", default=["1", "13", "26"], help="目标 MoE 层号列表（默认 1 13 26）")
    ap.add_argument(
        "--src-mode",
        choices=["same", "prev", "hybrid"],
        default="hybrid",
        help="输入源层模式：hybrid=首层用末层+其余同层（默认），same=全同层，prev=上一层预测下一层",
    )
    ap.add_argument(
        "--schemes",
        nargs="+",
        choices=["d2", "d3", "d4", "ms234"],
        default=["d2", "d3", "d4", "ms234"],
        help="要训练的方案列表：默认同时训练方案1的 d2/d3/d4 三个独立单步头 + 方案2的 ms234 分步多头",
    )
    ap.add_argument("--mlp-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="输出根目录（默认独立目录 longrange_schemes_<src_mode>）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name, train_pool_dir = resolve_data_dir(args.model)
    npz_paths = sorted(p for p in train_pool_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not npz_paths:
        raise SystemExit(f"目录为空: {train_pool_dir}")

    meta = load_meta(train_pool_dir)
    all_layers, D, E, k = inspect_first_trace(npz_paths[0])

    if len(args.layers) == 1 and args.layers[0].lower() == "all":
        target_layers = list(all_layers)
    else:
        target_layers = [int(x) for x in args.layers]
        for lv in target_layers:
            if lv not in all_layers:
                raise SystemExit(f"层号 {lv} 不在该模型的 MoE 层列表中: {all_layers}")

    train_paths, val_paths = stratified_split(npz_paths, meta, args.val_ratio, args.seed)
    out_dir = (
        Path(args.out)
        if args.out
        else (RESULT_ROOT / model_name / f"longrange_schemes_{args.src_mode}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # 每个方案单独一个权重子目录，互不覆盖，也不碰上级 checkpoints_<src_mode>
    ckpt_dirs = {sc: (out_dir / f"checkpoints_{sc}") for sc in args.schemes}
    for d in ckpt_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    tty = sys.stdout.isatty()
    pos_w_single = torch.tensor((E - k) / max(float(k), 1.0), device=device, dtype=torch.float32)

    print(f"\n{C_BOLD}{C_BLUE}{'=' * 108}{C_RESET}")
    print(f"{C_BOLD}  长程预取方案消融训练 (方案1: 独立 d2/d3/d4 | 方案2: 分步多头 ms234)  |  模型: {model_name}{C_RESET}")
    print(f"{C_BLUE}{'=' * 108}{C_RESET}")
    print(f"  设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  数据: Train {len(train_paths)} 条 | Val {len(val_paths)} 条 | 目标层: {target_layers} | 方案: {args.schemes}")
    print(f"  独立输出根目录: {out_dir} (各方案分目录存放，绝不互相覆盖或覆盖旧权重)")
    print(f"{C_BLUE}{'-' * 108}{C_RESET}\n")

    per_scheme_rows: Dict[str, List[Dict]] = {sc: [] for sc in args.schemes}
    all_new_rows: List[Dict] = []

    for tgt_layer_id in target_layers:
        tgt_pos = all_layers.index(tgt_layer_id)
        if args.src_mode == "same":
            src_pos = tgt_pos
        elif args.src_mode == "hybrid":
            src_pos = (len(all_layers) - 1) if tgt_pos == 0 else tgt_pos
        else:
            src_pos = (tgt_pos - 1) % len(all_layers)
        src_layer_id = all_layers[src_pos]
        pair_tag = f"L{src_layer_id:02d}->L{tgt_layer_id:02d}"

        t_load = time.monotonic()
        print(f"{C_BOLD}▶ 正在加载 {pair_tag} 激活数据到显存...{C_RESET}", end=" ", flush=True)
        va_h_np, va_z_np, va_tz_np, va_spans, va_topk_np = load_layer_pair_sequences(val_paths, src_pos, tgt_pos)
        tr_h_np, tr_z_np, tr_tz_np, tr_spans, tr_topk_np = load_layer_pair_sequences(train_paths, src_pos, tgt_pos)

        va_h = torch.from_numpy(va_h_np).to(device)
        va_z = torch.from_numpy(va_z_np).to(device)
        va_tz = va_z if src_pos == tgt_pos else torch.from_numpy(va_tz_np).to(device)
        va_topk = torch.from_numpy(va_topk_np).to(device)

        tr_h = torch.from_numpy(tr_h_np).to(device)
        tr_z = torch.from_numpy(tr_z_np).to(device)
        tr_tz = tr_z if src_pos == tgt_pos else torch.from_numpy(tr_tz_np).to(device)
        tr_topk = torch.from_numpy(tr_topk_np).to(device)
        print(
            f"完成 ({time.monotonic() - t_load:.1f}s | "
            f"Train {tr_topk.shape[0]:,} tokens, Val {va_topk.shape[0]:,} tokens)"
        )

        # ---------------- 方案 1：独立单步预测头 d=2, d=3, d=4 ----------------
        for d_step in (2, 3, 4):
            sc_tag = f"d{d_step}"
            if sc_tag not in args.schemes:
                continue

            torch.manual_seed(args.seed)
            tr_obs, tr_tseq, tr_tdec = build_task_indices(tr_spans, d_step, d_step)
            va_obs, va_tseq, va_tdec = build_task_indices(va_spans, d_step, d_step)
            tr_obs_t, tr_tseq_t, tr_tdec_t = (
                torch.from_numpy(tr_obs).to(device),
                torch.from_numpy(tr_tseq).to(device),
                torch.from_numpy(tr_tdec).to(device),
            )
            va_obs_t, va_tseq_t, va_tdec_t = (
                torch.from_numpy(va_obs).to(device),
                torch.from_numpy(va_tseq).to(device),
                torch.from_numpy(va_tdec).to(device),
            )

            net1 = SingleStepPrefetchMLP(D, E, mlp_dim=args.mlp_dim, dropout=args.dropout).to(device)
            n_params1 = sum(p.numel() for p in net1.parameters())
            opt1 = torch.optim.AdamW(net1.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.epochs)
            ckpt1 = ckpt_dirs[sc_tag] / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_d{d_step}.pt"

            print(
                f"\n{C_BOLD}  [{pair_tag} | 方案1 ({sc_tag}): 独立单步 t+{d_step} | "
                f"均活跃={float(k):.1f} | 参数量={n_params1 / 1e3:.1f}K]{C_RESET}"
            )
            best_val1 = float("inf")
            best_m1: Dict[str, float] = {}
            best_ep1 = 0
            n_train1 = tr_obs_t.shape[0]
            t_run1 = time.monotonic()

            for epoch in range(1, args.epochs + 1):
                net1.train()
                perm = torch.randperm(n_train1, device=device)
                ep_loss = 0.0
                for start in range(0, n_train1, args.batch_size):
                    idx = perm[start : start + args.batch_size]
                    h_in = tr_h[tr_obs_t[idx]].float()
                    z_in = tr_z[tr_obs_t[idx]].float()
                    tgt_mh = build_window_multihot(tr_topk, tr_tdec_t[idx], 1, E)
                    tgt_z = tr_tz[tr_tseq_t[idx]].float()

                    opt1.zero_grad(set_to_none=True)
                    pred = net1(h_in, z_in)
                    loss = single_step_loss(pred, tgt_mh, tgt_z, pos_weight=pos_w_single, bce_weight=args.bce_weight)
                    loss.backward()
                    opt1.step()
                    ep_loss += float(loss.item()) * idx.shape[0]

                sched1.step()
                m1 = evaluate_single_step(
                    net1, va_h, va_z, va_tz, va_topk,
                    va_obs_t, va_tseq_t, va_tdec_t,
                    k=k, pos_weight=pos_w_single, batch_size=args.batch_size, bce_weight=args.bce_weight,
                )
                is_best = m1["val_loss"] < best_val1
                if is_best:
                    best_val1 = m1["val_loss"]
                    best_m1 = m1
                    best_ep1 = epoch
                    torch.save(
                        {
                            "model": model_name,
                            "scheme": sc_tag,
                            "src_mode": args.src_mode,
                            "src_layer": src_layer_id,
                            "tgt_layer": tgt_layer_id,
                            "d_min": d_step,
                            "d_max": d_step,
                            "mlp_dim": args.mlp_dim,
                            "dropout": args.dropout,
                            "hidden_size": D,
                            "num_experts": E,
                            "top_k": k,
                            "pos_weight": float(pos_w_single.item()),
                            "best_epoch": epoch,
                            "metrics": m1,
                            "state_dict": {kk: vv.cpu() for kk, vv in net1.state_dict().items()},
                        },
                        ckpt1,
                    )
                render_epoch_bar(epoch, args.epochs, ep_loss / n_train1, m1, k, time.monotonic() - t_run1, is_best, tty)

            row1 = {
                "src_layer": src_layer_id,
                "tgt_layer": tgt_layer_id,
                "scheme": f"Scheme1_{sc_tag} (eval@t+{d_step})",
                "avg_active": round(best_m1["avg_active"], 2),
                "params_k": round(n_params1 / 1e3, 1),
                "best_epoch": best_ep1,
                "val_loss": round(best_m1["val_loss"], 5),
                "P@1": round(best_m1["p1"], 5),
                "P@2": round(best_m1["p2"], 5),
                "P@3": round(best_m1["p3"], 5),
                f"P@{k}": round(best_m1["pk"], 5),
                f"R@{k}": round(best_m1["r1k"], 5),
                f"R@{2*k}": round(best_m1["r2k"], 5),
                f"R@{3*k}": round(best_m1["r3k"], 5),
            }
            per_scheme_rows[sc_tag].append(row1)
            all_new_rows.append(row1)

        # ---------------- 方案 2：共享骨干分步多头 ms234 ----------------
        if "ms234" in args.schemes:
            torch.manual_seed(args.seed)
            tr_obs, tr_tseq, tr_tdec = build_task_indices(tr_spans, 2, 4)
            va_obs, va_tseq, va_tdec = build_task_indices(va_spans, 2, 4)
            tr_obs_t, tr_tseq_t, tr_tdec_t = (
                torch.from_numpy(tr_obs).to(device),
                torch.from_numpy(tr_tseq).to(device),
                torch.from_numpy(tr_tdec).to(device),
            )
            va_obs_t, va_tseq_t, va_tdec_t = (
                torch.from_numpy(va_obs).to(device),
                torch.from_numpy(va_tseq).to(device),
                torch.from_numpy(va_tdec).to(device),
            )

            net2 = MultiStepPrefetchMLP(D, E, num_steps=3, mlp_dim=args.mlp_dim, dropout=args.dropout).to(device)
            n_params2 = sum(p.numel() for p in net2.parameters())
            opt2 = torch.optim.AdamW(net2.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs)
            ckpt2 = ckpt_dirs["ms234"] / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_ms2_3_4.pt"

            print(
                f"\n{C_BOLD}  [{pair_tag} | 方案2 (ms234): 共享骨干分步多头 (t+2, t+3, t+4) -> 合成 [t+2,t+4] | "
                f"参数量={n_params2 / 1e3:.1f}K]{C_RESET}"
            )
            best_val2 = float("inf")
            best_m2: Dict[str, float] = {}
            best_ep2 = 0
            n_train2 = tr_obs_t.shape[0]
            t_run2 = time.monotonic()

            for epoch in range(1, args.epochs + 1):
                net2.train()
                perm = torch.randperm(n_train2, device=device)
                ep_loss = 0.0
                for start in range(0, n_train2, args.batch_size):
                    idx = perm[start : start + args.batch_size]
                    b_obs = tr_obs_t[idx]
                    b_tseq = tr_tseq_t[idx]
                    b_tdec = tr_tdec_t[idx]

                    h_in = tr_h[b_obs].float()
                    z_in = tr_z[b_obs].float()

                    opt2.zero_grad(set_to_none=True)
                    step_logits = net2(h_in, z_in)
                    step_loss = 0.0
                    for s in range(3):
                        mh_s = build_window_multihot(tr_topk, b_tdec + s, 1, E)
                        tz_s = tr_tz[b_tseq + s].float()
                        step_loss = step_loss + single_step_loss(
                            step_logits[:, s, :], mh_s, tz_s, pos_weight=pos_w_single, bce_weight=args.bce_weight
                        )
                    loss = step_loss / 3.0
                    loss.backward()
                    opt2.step()
                    ep_loss += float(loss.item()) * idx.shape[0]

                sched2.step()
                m2 = evaluate_multistep_234(
                    net2, va_h, va_z, va_tz, va_topk,
                    va_obs_t, va_tseq_t, va_tdec_t,
                    k=k, pos_weight=pos_w_single, batch_size=args.batch_size, bce_weight=args.bce_weight,
                )
                is_best = m2["val_loss"] < best_val2
                if is_best:
                    best_val2 = m2["val_loss"]
                    best_m2 = m2
                    best_ep2 = epoch
                    torch.save(
                        {
                            "model": model_name,
                            "scheme": "ms234",
                            "src_mode": args.src_mode,
                            "src_layer": src_layer_id,
                            "tgt_layer": tgt_layer_id,
                            "steps": [2, 3, 4],
                            "num_steps": 3,
                            "mlp_dim": args.mlp_dim,
                            "dropout": args.dropout,
                            "hidden_size": D,
                            "num_experts": E,
                            "top_k": k,
                            "pos_weight": float(pos_w_single.item()),
                            "best_epoch": epoch,
                            "metrics": m2,
                            "state_dict": {kk: vv.cpu() for kk, vv in net2.state_dict().items()},
                        },
                        ckpt2,
                    )
                render_epoch_bar(epoch, args.epochs, ep_loss / n_train2, m2, k, time.monotonic() - t_run2, is_best, tty)

            row2 = {
                "src_layer": src_layer_id,
                "tgt_layer": tgt_layer_id,
                "scheme": "Scheme2_ms234 (eval@[t+2,t+4])",
                "avg_active": round(best_m2["avg_active"], 2),
                "params_k": round(n_params2 / 1e3, 1),
                "best_epoch": best_ep2,
                "val_loss": round(best_m2["val_loss"], 5),
                "P@1": round(best_m2["p1"], 5),
                "P@2": round(best_m2["p2"], 5),
                "P@3": round(best_m2["p3"], 5),
                f"P@{k}": round(best_m2["pk"], 5),
                f"R@{k}": round(best_m2["r1k"], 5),
                f"R@{2*k}": round(best_m2["r2k"], 5),
                f"R@{3*k}": round(best_m2["r3k"], 5),
            }
            per_scheme_rows["ms234"].append(row2)
            all_new_rows.append(row2)

        del tr_h, tr_z, tr_tz, tr_topk, va_h, va_z, va_tz, va_topk
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print()

    # 按各方案独立保存 + 总汇总增量更新，互不覆盖
    for sc, rows in per_scheme_rows.items():
        if rows:
            sc_csv = out_dir / f"val_summary_{sc}.csv"
            upsert_csv(sc_csv, rows)
            print(f"  [{sc}] 独立验证结果已更新 -> {sc_csv} | 权重目录 -> {ckpt_dirs[sc]}")

    all_csv = out_dir / "val_schemes_all.csv"
    upsert_csv(all_csv, all_new_rows)
    print(f"  [汇总] 全部新方案验证汇总   -> {all_csv}\n")


if __name__ == "__main__":
    main()
