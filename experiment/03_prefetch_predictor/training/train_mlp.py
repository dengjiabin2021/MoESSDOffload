"""实验三（训练步骤）：基于离线采集的 Router 前激活向量与路由分数，训练轻量级 MLP 预取预测网络。

特点：
- 极简纯单步 MLP 结构（输入当前步 Router 前激活向量 h 与路由分数 z，直接预测未来第 d 步的专家分布）；
- 提前距离 `--distances` 与训练层 `--layers` 均可自由配置（默认先跑第 1、13、26 层，d=1 和 d=3）；
- 按请求类别分层切分 train / val（默认 8:2，即 1,200 训练 + 300 验证），同一条请求绝不跨集泄漏；
- 按层加载并常驻 GPU 显存，终端实时展示彩色进度条、训练/验证 Loss 及验证集 Top-k / Top-2k / Top-3k 预测准确率。

用法示例（在项目根目录下执行）：
  # 先跑 3 个代表层 (第 1、13、26 层)，分别训练 d=1 和 d=3：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers 1 13 26 --distances 1 3

  # 仅评估已训练好的权重（不重训，输出 P@1/P@2/P@3 及未来窗口命中率）：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers 1 13 26 --distances 1 3 --eval-only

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
    """按请求类别分层划分 train / val，确保各类别比例一致且同一请求不跨集。"""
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
    """一次读取某一个 MoE 层的全部请求序列并拼成紧凑连续数组（常驻 GPU 显存）。"""
    h_chunks, z_chunks, topk_chunks = [], [], []
    spans: List[Tuple[int, int, int]] = []
    offset = 0
    for p in paths:
        with np.load(p) as z:
            h = z["hidden_states"][layer_idx]          # [P_tail + T, D]
            rz = z["router_logits"][layer_idx]         # [P_tail + T, E]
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """根据提前距离 d 生成所有合法样本的全局索引（严格因果，无跨请求越界）。

    额外返回 `win_valid`（bool 数组）：标记该样本对应的未来窗口 [obs+1 .. obs+d]
    是否全部落在解码阶段内（即 t >= d - 1），用于统计窗口精确率。
    """
    obs_list, tgt_seq_list, tgt_dec_list, win_valid_list = [], [], [], []
    dec_offset = 0
    for seq_offset, p_tail, T in spans:
        for t in range(T):
            rel_tgt = p_tail + t
            rel_obs = rel_tgt - distance
            if rel_obs >= 0:
                obs_list.append(seq_offset + rel_obs)
                tgt_seq_list.append(seq_offset + rel_tgt)
                tgt_dec_list.append(dec_offset + t)
                win_valid_list.append(t >= distance - 1)
        dec_offset += T
    return (
        np.array(obs_list, dtype=np.int64),
        np.array(tgt_seq_list, dtype=np.int64),
        np.array(tgt_dec_list, dtype=np.int64),
        np.array(win_valid_list, dtype=np.bool_),
    )


class PrefetchMLP(nn.Module):
    """极简两层 MLP 预取预测器：输入当前步 [h, z]，直接输出未来第 d 步的专家打分。"""

    def __init__(self, hidden_size: int, num_experts: int, mlp_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size + num_experts, mlp_dim),
            nn.LayerNorm(mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_experts),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, z], dim=-1)) + self.res_scale * z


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
    win_valid: torch.Tensor,
    distance: int,
    k: int,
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
    win_hits = {b: 0 for b in (1, 3, k)}
    win_n = 0
    max_b = max(max(prec_ks), max(recall_ks))

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_obs = obs_idx[start:end]
        b_tgt_seq = tgt_seq_idx[start:end]
        b_tgt_dec = tgt_dec_idx[start:end]
        b_win_valid = win_valid[start:end]

        h_in = val_h[b_obs].float()
        z_in = val_z[b_obs].float()
        tgt_z = val_z[b_tgt_seq].float()
        tgt_k = val_topk[b_tgt_dec].long()

        pred = model(h_in, z_in)
        loss = compute_loss(pred, tgt_z, tgt_k, bce_weight=bce_weight)
        total_loss += float(loss.item()) * (end - start)

        pred_top = torch.topk(pred, k=max_b, dim=-1).indices  # [B, max_b]

        # 精确目标步 (t+d) 的 Precision@1/2/3/k：预测前 b 个里有几个真正被激活
        tgt_mask = torch.zeros((end - start, E), dtype=torch.bool, device=pred.device)
        tgt_mask.scatter_(1, tgt_k, True)
        pred_hit_flags = tgt_mask.gather(1, pred_top)  # [B, max_b]
        for b in prec_ks:
            prec_hits[b] += int(pred_hit_flags[:, :b].sum().item())

        # 精确目标步 (t+d) 的 Recall@k/2k/3k：真实 k 个专家里有几个落在预测前 b 名中
        for b in recall_ks:
            recall_hits[b] += int(pred_hit_flags[:, :b].sum().item())

        # 未来窗口 [t+1 .. t+d] 精确率：预测前 b 个专家是否在未来 d 步内至少被激活过一次
        if b_win_valid.any():
            v_dec = b_tgt_dec[b_win_valid]
            v_pred = pred_top[b_win_valid]
            win_mask = torch.zeros((v_dec.shape[0], E), dtype=torch.bool, device=pred.device)
            for step in range(distance):
                win_mask.scatter_(1, val_topk[v_dec - step].long(), True)
            v_hit_flags = win_mask.gather(1, v_pred)
            for b in (1, 3, k):
                win_hits[b] += int(v_hit_flags[:, :b].sum().item())
            win_n += int(v_dec.shape[0])

    denom_k = n * k
    out = {
        "val_loss": total_loss / n,
        "p1": prec_hits[1] / (n * 1),
        "p2": prec_hits[2] / (n * 2),
        "p3": prec_hits[3] / (n * 3),
        "top_1k": recall_hits[k] / denom_k,
        "top_2k": recall_hits[2 * k] / denom_k,
        "top_3k": recall_hits[3 * k] / denom_k,
        "win_p1": win_hits[1] / max(win_n * 1, 1),
        "win_p3": win_hits[3] / max(win_n * 3, 1),
        "win_pk": win_hits[k] / max(win_n * k, 1),
    }
    return out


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
    ap.add_argument("--mlp-dim", type=int, default=256, help="MLP 隐藏层宽度")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    ap.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例（默认 0.2 -> 1200 train / 300 val）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true", help="仅加载已保存权重做验证集诊断，不重新训练")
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

    mode_label = "仅评估诊断 (--eval-only)" if args.eval_only else "训练 + 验证"
    print(f"\n{C_BOLD}{C_BLUE}{'=' * 96}{C_RESET}")
    print(f"{C_BOLD}  MoE 轻量级预取 MLP [{mode_label}]  |  模型: {model_name}{C_RESET}")
    print(f"{C_BLUE}{'=' * 96}{C_RESET}")
    print(f"  设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  数据: 共 {len(npz_paths)} 条请求 -> Train {len(train_paths)} 条 | Val {len(val_paths)} 条 (按类别分层)")
    print(f"  维度: D={D}, E={E}, Top-k={k} | 层: {target_layers} | 提前距离 d: {args.distances}")
    if not args.eval_only:
        print(f"  超参: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}, mlp_dim={args.mlp_dim}")
    print(f"{C_BLUE}{'-' * 96}{C_RESET}\n")

    summary_rows: List[Dict] = []

    for layer_id in target_layers:
        layer_pos = all_layers.index(layer_id)
        t_load = time.monotonic()
        print(f"{C_BOLD}▶ 正在加载 Layer {layer_id:02d} 激活数据到显存...{C_RESET}", end=" ", flush=True)
        va_h_np, va_z_np, va_spans, va_topk_np = load_layer_sequences(val_paths, layer_pos)
        va_h = torch.from_numpy(va_h_np).to(device)
        va_z = torch.from_numpy(va_z_np).to(device)
        va_topk = torch.from_numpy(va_topk_np).to(device)

        if not args.eval_only:
            tr_h_np, tr_z_np, tr_spans, tr_topk_np = load_layer_sequences(train_paths, layer_pos)
            tr_h = torch.from_numpy(tr_h_np).to(device)
            tr_z = torch.from_numpy(tr_z_np).to(device)
            tr_topk = torch.from_numpy(tr_topk_np).to(device)
            print(f"完成 ({time.monotonic() - t_load:.1f}s | Train {tr_topk.shape[0]:,} tokens, Val {va_topk.shape[0]:,} tokens)")
        else:
            print(f"完成 ({time.monotonic() - t_load:.1f}s | Val {va_topk.shape[0]:,} tokens)")

        for d in args.distances:
            va_obs, va_tseq, va_tdec, va_wval = build_step_indices(va_spans, distance=d)
            va_obs_t = torch.from_numpy(va_obs).to(device)
            va_tseq_t = torch.from_numpy(va_tseq).to(device)
            va_tdec_t = torch.from_numpy(va_tdec).to(device)
            va_wval_t = torch.from_numpy(va_wval).to(device)

            ckpt_path = ckpt_dir / f"mlp_L{layer_id:02d}_d{d}.pt"

            if args.eval_only:
                if not ckpt_path.is_file():
                    raise SystemExit(f"未找到已保存权重: {ckpt_path}")
                ckpt = torch.load(ckpt_path, map_location=device)
                net = PrefetchMLP(
                    hidden_size=int(ckpt["hidden_size"]),
                    num_experts=int(ckpt["num_experts"]),
                    mlp_dim=int(ckpt["mlp_dim"]),
                ).to(device)
                net.load_state_dict(ckpt["state_dict"])
                n_params = sum(p.numel() for p in net.parameters())
                best_metrics = evaluate(
                    net, va_h, va_z, va_topk,
                    va_obs_t, va_tseq_t, va_tdec_t, va_wval_t,
                    distance=d, k=k, batch_size=args.batch_size, bce_weight=args.bce_weight,
                )
                best_epoch = -1
                print(
                    f"  [Layer {layer_id:02d} | d={d}] "
                    f"P@1={C_GREEN}{best_metrics['p1']:5.2%}{C_RESET} | "
                    f"P@2={best_metrics['p2']:5.2%} | P@3={C_GREEN}{best_metrics['p3']:5.2%}{C_RESET} | "
                    f"Top{k}={best_metrics['top_1k']:5.2%} | Top{2*k}={best_metrics['top_2k']:5.2%} | "
                    f"Win[1..{d}] P@1={best_metrics['win_p1']:5.2%} P@3={best_metrics['win_p3']:5.2%}"
                )
            else:
                tr_obs, tr_tseq, tr_tdec, _ = build_step_indices(tr_spans, distance=d)
                tr_obs_t = torch.from_numpy(tr_obs).to(device)
                tr_tseq_t = torch.from_numpy(tr_tseq).to(device)
                tr_tdec_t = torch.from_numpy(tr_tdec).to(device)

                net = PrefetchMLP(hidden_size=D, num_experts=E, mlp_dim=args.mlp_dim).to(device)
                n_params = sum(p.numel() for p in net.parameters())
                opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

                print(f"\n{C_BOLD}  [Layer {layer_id:02d} | 提前距离 d={d} | 参数量={n_params / 1e3:.1f}K]{C_RESET}")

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
                        h_in = tr_h[tr_obs_t[idx]].float()
                        z_in = tr_z[tr_obs_t[idx]].float()
                        tgt_z = tr_z[tr_tseq_t[idx]].float()
                        tgt_k = tr_topk[tr_tdec_t[idx]].long()

                        opt.zero_grad(set_to_none=True)
                        pred = net(h_in, z_in)
                        loss = compute_loss(pred, tgt_z, tgt_k, bce_weight=args.bce_weight)
                        loss.backward()
                        opt.step()
                        epoch_loss += float(loss.item()) * idx.shape[0]

                    sched.step()
                    train_loss = epoch_loss / n_train
                    val_metrics = evaluate(
                        net, va_h, va_z, va_topk,
                        va_obs_t, va_tseq_t, va_tdec_t, va_wval_t,
                        distance=d, k=k, batch_size=args.batch_size, bce_weight=args.bce_weight,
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
                                "hidden_size": D,
                                "num_experts": E,
                                "top_k": k,
                                "mlp_dim": args.mlp_dim,
                                "state_dict": net.state_dict(),
                                "val_metrics": best_metrics,
                            },
                            ckpt_path,
                        )

                    render_epoch_bar(
                        epoch, args.epochs, train_loss, val_metrics,
                        k=k, elapsed=time.monotonic() - t_run, is_best=is_best, tty=tty,
                    )

            summary_rows.append({
                "layer": layer_id,
                "distance": d,
                "params_k": round(n_params / 1e3, 1),
                "best_epoch": best_epoch,
                "val_loss": round(best_metrics["val_loss"], 5),
                "val_p1": round(best_metrics["p1"], 5),
                "val_p2": round(best_metrics["p2"], 5),
                "val_p3": round(best_metrics["p3"], 5),
                f"val_top{k}_acc": round(best_metrics["top_1k"], 5),
                f"val_top{2*k}_acc": round(best_metrics["top_2k"], 5),
                f"val_top{3*k}_acc": round(best_metrics["top_3k"], 5),
                "win_p1": round(best_metrics["win_p1"], 5),
                "win_p3": round(best_metrics["win_p3"], 5),
                f"win_p{k}": round(best_metrics["win_pk"], 5),
            })

        if not args.eval_only:
            del tr_h, tr_z, tr_topk
        del va_h, va_z, va_topk
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print()

    csv_path = out_dir / ("eval_diagnosis.csv" if args.eval_only else "summary.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)

    print(f"{C_BOLD}{C_BLUE}{'=' * 110}{C_RESET}")
    print(f"{C_BOLD}  验证集最终结果汇总 ({model_name}){C_RESET}")
    print(f"{C_BLUE}{'-' * 110}{C_RESET}")
    print(
        f"  {'Layer':>5} | {'d':>2} | {'ValLoss':>7} | "
        f"{'P@1':>7} | {'P@2':>7} | {'P@3':>7} | {f'Top-{k}':>7} | {f'Top-{2*k}':>7} | "
        f"{'WinP@1':>7} | {'WinP@3':>7} | {f'WinP@{k}':>7}"
    )
    print(f"  {'-' * 106}")
    for r in summary_rows:
        print(
            f"  {r['layer']:>5} | {r['distance']:>2} | {r['val_loss']:>7.4f} | "
            f"{r['val_p1']:>6.2%} | {r['val_p2']:>6.2%} | {r['val_p3']:>6.2%} | "
            f"{r[f'val_top{k}_acc']:>6.2%} | {r[f'val_top{2*k}_acc']:>6.2%} | "
            f"{r['win_p1']:>6.2%} | {r['win_p3']:>6.2%} | {r[f'win_p{k}']:>6.2%}"
        )
    print(f"{C_BLUE}{'=' * 110}{C_RESET}")
    print(f"  结果表已保存 -> {csv_path}")
    if not args.eval_only:
        print(f"  模型权重已保存 -> {ckpt_dir}")
    print()


if __name__ == "__main__":
    main()
