"""实验三（训练步骤）：基于离线采集的 Router 前激活向量与路由分数，训练轻量级 MLP 预取预测网络。

特点：
- 极简纯 MLP 结构，同时支持短程 (d=1) 与长程 (如 d=3, 4, 6...)，提前距离 `--distances` 与训练层 `--layers` 均可自由配置；
- 按请求类别分层切分 train / val（默认 8:2，即 1,200 训练 + 300 验证），同一条请求绝不跨集泄漏；
- 按层加载并常驻 GPU 显存（单层仅占 ~1.5 GB 显存），在 A800 上单层 30 轮只需十余秒；
- 终端实时展示彩色进度条、训练/验证 Loss 及验证集 Top-k / Top-2k / Top-3k 预测准确率。

用法示例（在项目根目录下执行）：
  # 先跑 3 个代表层 (第 1、13、26 层)，分别训练 d=1 和 d=3：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers 1 13 26 --distances 1 3

  # 后续跑全部 26 层：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers all --distances 1 3
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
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

# ANSI 终端配色
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_BLUE = "\033[34m"
C_DIM = "\033[2m"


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
    """按请求类别分层划分 train / val，确保各类别在训练集和验证集中比例一致且请求零重叠。"""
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


def load_layer_sequences(
    paths: Sequence[Path],
    layer_idx: int,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]], np.ndarray]:
    """一次读取某一个 MoE 层的全部请求序列并拼成紧凑连续数组（便于常驻 GPU 显存）。

    返回：
    - `all_h`       : float16 [total_saved_tokens, D]
    - `all_z`       : float16 [total_saved_tokens, E]
    - `spans`       : list of (offset_in_all, prefill_tail_len, decode_steps)
    - `all_topk`    : int16   [total_decode_tokens, k]
    """
    h_chunks, z_chunks, topk_chunks = [], [], []
    spans: List[Tuple[int, int, int]] = []
    offset = 0
    for p in paths:
        with np.load(p) as z:
            h = z["hidden_states"][layer_idx]   # [P_tail + T, D]
            rz = z["router_logits"][layer_idx]  # [P_tail + T, E]
            dec_idx = z["decode_topk_idx"][layer_idx]  # [T, k]
            p_tail = int(z["prefill_tail_len"])
            T = int(dec_idx.shape[0])
        if T == 0:
            continue
        h_chunks.append(h)
        z_chunks.append(rz)
        topk_chunks.append(dec_idx)
        spans.append((offset, p_tail, T))
        offset += h.shape[0]

    return (
        np.concatenate(h_chunks, axis=0),
        np.concatenate(z_chunks, axis=0),
        spans,
        np.concatenate(topk_chunks, axis=0),
    )


def build_step_indices(
    spans: Sequence[Tuple[int, int, int]],
    distance: int,
    window: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据提前距离 d 和历史窗口 w 生成所有合法样本的全局索引（严格因果，无跨请求越界）。

    返回：
    - `obs_end_idx` : int64 [N]，观测窗口末尾在 all_h / all_z 中的下标（窗口为 [obs-w+1 .. obs]）
    - `tgt_seq_idx` : int64 [N]，目标步在 all_z 中的下标
    - `tgt_dec_idx` : int64 [N]，目标步在 all_topk 中的下标
    """
    obs_list, tgt_seq_list, tgt_dec_list = [], [], []
    dec_offset = 0
    for seq_offset, p_tail, T in spans:
        for t in range(T):
            rel_tgt = p_tail + t
            rel_obs = rel_tgt - distance
            if rel_obs - window + 1 >= 0:
                obs_list.append(seq_offset + rel_obs)
                tgt_seq_list.append(seq_offset + rel_tgt)
                tgt_dec_list.append(dec_offset + t)
        dec_offset += T
    return (
        np.array(obs_list, dtype=np.int64),
        np.array(tgt_seq_list, dtype=np.int64),
        np.array(tgt_dec_list, dtype=np.int64),
    )


class PrefetchMLP(nn.Module):
    """极简轻量级 MLP 预取预测器（支持单步 w=1 与多步历史窗口 w>1）。"""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        window: int = 1,
        bottleneck: int = 64,
        mlp_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window = window
        self.num_experts = num_experts
        if window == 1:
            in_dim = hidden_size + num_experts
            self.step_proj = None
        else:
            self.step_proj = nn.Sequential(
                nn.Linear(hidden_size, bottleneck),
                nn.LayerNorm(bottleneck),
                nn.SiLU(),
            )
            in_dim = window * (bottleneck + num_experts)

        self.net = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_experts),
        )
        # 残差缩放系数（对最近一步路由分数做轻度残差锚定，加快收敛）
        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, h_win: torch.Tensor, z_win: torch.Tensor) -> torch.Tensor:
        """
        h_win: [B, w, D]
        z_win: [B, w, E]
        返回预测的专家打分 logits: [B, E]
        """
        z_last = z_win[:, -1, :]
        if self.window == 1:
            feat = torch.cat([h_win[:, 0, :], z_last], dim=-1)
        else:
            h_low = self.step_proj(h_win)  # [B, w, bottleneck]
            feat = torch.cat([h_low, z_win], dim=-1).flatten(start_dim=1)
        return self.net(feat) + self.res_scale * z_last


def gather_window(seq_tensor: torch.Tensor, obs_end: torch.Tensor, window: int) -> torch.Tensor:
    """从连续显存序列 `[M, C]` 中按 `[B]` 索引批量取出 `[B, w, C]` 历史窗口。"""
    offsets = torch.arange(-(window - 1), 1, device=obs_end.device)  # [w]
    idx = obs_end[:, None] + offsets[None, :]                        # [B, w]
    return seq_tensor[idx].float()


def compute_loss(
    pred_logits: torch.Tensor,
    target_logits: torch.Tensor,
    target_topk: torch.Tensor,
    bce_weight: float = 1.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """KL 散度蒸馏（全专家分布） + Top-k 多标签 BCE 联合损失。"""
    log_p = F.log_softmax(pred_logits / temperature, dim=-1)
    q = F.softmax(target_logits / temperature, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean") * (temperature ** 2)

    multi_hot = torch.zeros_like(pred_logits)
    multi_hot.scatter_(1, target_topk, 1.0)
    E = pred_logits.shape[-1]
    k = target_topk.shape[-1]
    pos_weight = torch.tensor((E - k) / max(k, 1), device=pred_logits.device, dtype=pred_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(pred_logits, multi_hot, pos_weight=pos_weight)
    return kl + bce_weight * bce


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_h: torch.Tensor,
    val_z: torch.Tensor,
    val_topk: torch.Tensor,
    obs_idx: torch.Tensor,
    tgt_seq_idx: torch.Tensor,
    tgt_dec_idx: torch.Tensor,
    window: int,
    k: int,
    batch_size: int,
    bce_weight: float,
) -> Dict[str, float]:
    model.eval()
    n = obs_idx.shape[0]
    total_loss = 0.0
    hits = {k: 0, 2 * k: 0, 3 * k: 0}
    max_b = 3 * k

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_obs = obs_idx[start:end]
        b_tgt_seq = tgt_seq_idx[start:end]
        b_tgt_dec = tgt_dec_idx[start:end]

        h_win = gather_window(val_h, b_obs, window)
        z_win = gather_window(val_z, b_obs, window)
        tgt_z = val_z[b_tgt_seq].float()
        tgt_k = val_topk[b_tgt_dec].long()

        pred = model(h_win, z_win)
        loss = compute_loss(pred, tgt_z, tgt_k, bce_weight=bce_weight)
        total_loss += float(loss.item()) * (end - start)

        # 一次性取预测 Top-(3k)，统计 Top-k / Top-2k / Top-3k 对真实 k 个专家的覆盖率
        pred_top = torch.topk(pred, k=max_b, dim=-1).indices  # [B, 3k]
        for B_cap in (k, 2 * k, 3 * k):
            # 比较 [B, B_cap, 1] 与 [B, 1, k]
            matched = (pred_top[:, :B_cap, None] == tgt_k[:, None, :]).any(dim=1)  # [B, k]
            hits[B_cap] += int(matched.sum().item())

    denom = n * k
    return {
        "val_loss": total_loss / n,
        "top_1k": hits[k] / denom,
        "top_2k": hits[2 * k] / denom,
        "top_3k": hits[3 * k] / denom,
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
    filled = int(20 * frac)
    bar = f"{'█' * filled}{'░' * (20 - filled)}"
    star = f" {C_YELLOW}★ best{C_RESET}" if is_best else ""
    line = (
        f"  Epoch {epoch:02d}/{epochs:02d} [{C_CYAN}{bar}{C_RESET}] {frac:5.1%} | "
        f"train={train_loss:.4f} | val={metrics['val_loss']:.4f} | "
        f"Top{k}={C_GREEN}{metrics['top_1k']:5.2%}{C_RESET} | "
        f"Top{2*k}={metrics['top_2k']:5.2%} | Top{3*k}={metrics['top_3k']:5.2%} | "
        f"{elapsed:.1f}s{star}"
    )
    if tty:
        print("\r" + line + "\033[K", end="" if epoch < epochs else "\n", flush=True)
    else:
        print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型简称 (deepseek | qwen) 或数据目录名")
    ap.add_argument("--layers", nargs="+", default=["1", "13", "26"], help="要训练的 MoE 层号列表，或传 all 跑全部层")
    ap.add_argument("--distances", type=int, nargs="+", default=[1, 3], help="提前预测距离列表 d（默认 1 和 3）")
    ap.add_argument("--window", type=int, default=0, help="历史输入窗口长度 w（0 表示自动：d=1 用 w=1，d>1 用 w=4）")
    ap.add_argument("--mlp-dim", type=int, default=256, help="MLP 隐藏层宽度")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    ap.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例（默认 0.2 -> 1200 train / 300 val）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="输出目录（默认 result/prefetch_predictor/<模型名>）")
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
    out_dir = Path(args.out) if args.out else (RESULT_ROOT / model_name)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tty = sys.stdout.isatty()

    # 打印美观的任务概览头
    print(f"\n{C_BOLD}{C_BLUE}{'=' * 86}{C_RESET}")
    print(f"{C_BOLD}  MoE 轻量级预取 MLP 训练  |  模型: {model_name}{C_RESET}")
    print(f"{C_BLUE}{'=' * 86}{C_RESET}")
    print(f"  设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  数据: 共 {len(npz_paths)} 条请求 -> Train {len(train_paths)} 条 | Val {len(val_paths)} 条 (按类别分层)")
    print(f"  维度: D={D}, E={E}, Top-k={k} | 训练层: {target_layers} | 提前距离 d: {args.distances}")
    print(f"  超参: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}, mlp_dim={args.mlp_dim}")
    print(f"{C_BLUE}{'-' * 86}{C_RESET}\n")

    summary_rows: List[Dict] = []

    for layer_id in target_layers:
        layer_pos = all_layers.index(layer_id)
        t_load = time.monotonic()
        print(f"{C_BOLD}▶ 正在加载 Layer {layer_id:02d} 激活数据到显存...{C_RESET}", end=" ", flush=True)
        tr_h_np, tr_z_np, tr_spans, tr_topk_np = load_layer_sequences(train_paths, layer_pos)
        va_h_np, va_z_np, va_spans, va_topk_np = load_layer_sequences(val_paths, layer_pos)

        tr_h = torch.from_numpy(tr_h_np).to(device)
        tr_z = torch.from_numpy(tr_z_np).to(device)
        tr_topk = torch.from_numpy(tr_topk_np).to(device)
        va_h = torch.from_numpy(va_h_np).to(device)
        va_z = torch.from_numpy(va_z_np).to(device)
        va_topk = torch.from_numpy(va_topk_np).to(device)
        print(f"完成 ({time.monotonic() - t_load:.1f}s | Train {tr_topk.shape[0]:,} tokens, Val {va_topk.shape[0]:,} tokens)")

        for d in args.distances:
            w = args.window if args.window > 0 else (1 if d == 1 else 4)
            tr_obs, tr_tseq, tr_tdec = build_step_indices(tr_spans, distance=d, window=w)
            va_obs, va_tseq, va_tdec = build_step_indices(va_spans, distance=d, window=w)

            tr_obs_t = torch.from_numpy(tr_obs).to(device)
            tr_tseq_t = torch.from_numpy(tr_tseq).to(device)
            tr_tdec_t = torch.from_numpy(tr_tdec).to(device)
            va_obs_t = torch.from_numpy(va_obs).to(device)
            va_tseq_t = torch.from_numpy(va_tseq).to(device)
            va_tdec_t = torch.from_numpy(va_tdec).to(device)

            net = PrefetchMLP(
                hidden_size=D,
                num_experts=E,
                window=w,
                mlp_dim=args.mlp_dim,
            ).to(device)
            n_params = sum(p.numel() for p in net.parameters())
            opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

            print(f"\n{C_BOLD}  [Layer {layer_id:02d} | d={d} | window={w} | 参数量={n_params / 1e3:.1f}K]{C_RESET}")

            best_val = float("inf")
            best_metrics: Dict[str, float] = {}
            best_epoch = 0
            n_train = tr_obs_t.shape[0]
            t_run = time.monotonic()

            for epoch in range(1, args.epochs + 1):
                net.train()
                perm = torch.randperm(n_train, device=device)
                epoch_loss = 0.0

                for start in range(0, n_train, args.batch_size):
                    idx = perm[start : start + args.batch_size]
                    h_win = gather_window(tr_h, tr_obs_t[idx], w)
                    z_win = gather_window(tr_z, tr_obs_t[idx], w)
                    tgt_z = tr_z[tr_tseq_t[idx]].float()
                    tgt_k = tr_topk[tr_tdec_t[idx]].long()

                    opt.zero_grad(set_to_none=True)
                    pred = net(h_win, z_win)
                    loss = compute_loss(pred, tgt_z, tgt_k, bce_weight=args.bce_weight)
                    loss.backward()
                    opt.step()
                    epoch_loss += float(loss.item()) * idx.shape[0]

                sched.step()
                train_loss = epoch_loss / n_train
                val_metrics = evaluate(
                    net, va_h, va_z, va_topk,
                    va_obs_t, va_tseq_t, va_tdec_t,
                    window=w, k=k, batch_size=args.batch_size, bce_weight=args.bce_weight,
                )

                is_best = val_metrics["val_loss"] < best_val
                if is_best:
                    best_val = val_metrics["val_loss"]
                    best_metrics = dict(val_metrics)
                    best_epoch = epoch
                    torch.save(
                        {
                            "model_name": model_name,
                            "layer": layer_id,
                            "distance": d,
                            "window": w,
                            "hidden_size": D,
                            "num_experts": E,
                            "top_k": k,
                            "mlp_dim": args.mlp_dim,
                            "state_dict": net.state_dict(),
                            "val_metrics": best_metrics,
                        },
                        ckpt_dir / f"mlp_L{layer_id:02d}_d{d}.pt",
                    )

                render_epoch_bar(
                    epoch, args.epochs, train_loss, val_metrics,
                    k=k, elapsed=time.monotonic() - t_run, is_best=is_best, tty=tty,
                )

            summary_rows.append({
                "layer": layer_id,
                "distance": d,
                "window": w,
                "params_k": round(n_params / 1e3, 1),
                "best_epoch": best_epoch,
                "val_loss": round(best_metrics["val_loss"], 5),
                f"val_top{k}_acc": round(best_metrics["top_1k"], 5),
                f"val_top{2*k}_acc": round(best_metrics["top_2k"], 5),
                f"val_top{3*k}_acc": round(best_metrics["top_3k"], 5),
            })

        # 释放当前层显存再加载下一层
        del tr_h, tr_z, tr_topk, va_h, va_z, va_topk
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print()

    # 打印最终汇总对比表
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)

    print(f"{C_BOLD}{C_BLUE}{'=' * 86}{C_RESET}")
    print(f"{C_BOLD}  验证集最终结果汇总 ({model_name}){C_RESET}")
    print(f"{C_BLUE}{'-' * 86}{C_RESET}")
    print(
        f"  {'Layer':>6} | {'距离 d':>6} | {'窗口 w':>6} | {'参数量':>8} | "
        f"{'Val Loss':>9} | {f'Top-{k}':>8} | {f'Top-{2*k}':>8} | {f'Top-{3*k}':>8}"
    )
    print(f"  {'-' * 82}")
    for r in summary_rows:
        print(
            f"  {r['layer']:>6} | {r['distance']:>6} | {r['window']:>6} | {r['params_k']:>6.1f}K | "
            f"{r['val_loss']:>9.4f} | {r[f'val_top{k}_acc']:>7.2%} | "
            f"{r[f'val_top{2*k}_acc']:>7.2%} | {r[f'val_top{3*k}_acc']:>7.2%}"
        )
    print(f"{C_BLUE}{'=' * 86}{C_RESET}")
    print(f"  结果表已保存 -> {csv_path}")
    print(f"  模型权重已保存 -> {ckpt_dir}\n")


if __name__ == "__main__":
    main()
