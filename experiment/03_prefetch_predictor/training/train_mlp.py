"""实验三（训练步骤）：基于离线采集的 Router 前激活向量与路由分数，训练长短程轻量级 MLP 预取预测网络。

设计要点：
1. 短程（如 task=1，即精确下一步 t+1）：服务 RAM -> VRAM，采用 KL + Top-k BCE 联合损失；
2. 长程（如 task=2-4，即未来窗口 [t+2, t+4]，与 t+1 零重叠）：服务 SSD -> RAM 预加载与防淘汰，
   采用窗口多标签 BCE 损失，直接预测未来几步内至少被激活一次的活跃专家工作集；
3. 网络结构（固定轻量参数量 ~705K）：
   - 输入拼接：[当前层激活 h_t, 当前路由分数 z_t, 上一步 Top-k 专家 one-hot]；
   - 主干：两层 MLP (Linear -> LayerNorm -> SiLU -> Dropout -> Linear)，末层零初始化；
   - 残差热启动（借鉴 Edge0）：并联一条线性直连支路 W_skip(h_t)，用真实 Router 权重 router_weights.npz
     直接初始化，使训练从“原 Router 直接打分”出发，MLP 只学习跨步残差修正。
4. 支持 `--src-layer` 指定输入源层（例如用上一步深层 Layer 26 预测下一步浅层 Layer 1）。

用法示例（在项目根目录下执行）：
  # 1) 在 L1 / L13 / L26 上分别训练短程 (t+1) 和长程窗口 ([t+2, t+4])：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers 1 13 26 --tasks 1 2-4

  # 2) 对照测试：用上一步最后一层 (Layer 26) 的激活预测浅层 Layer 1：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers 1 --src-layer 26 --tasks 1 2-4

  # 3) 仅评估已保存权重：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/training/train_mlp.py \
    --model deepseek --layers 1 13 26 --tasks 1 2-4 --eval-only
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

# ANSI 终端配色
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_BLUE = "\033[34m"


def parse_task(spec: str) -> Tuple[int, int, str]:
    """解析任务跨度：'1' -> (1, 1, 'd1')，'2-4' -> (2, 4, 'w2_4')。"""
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


def resolve_data_dir(model_arg: str) -> Tuple[str, Path, Path]:
    """返回 (模型名, train_pool 目录, model_root 目录)。"""
    key = MODEL_ALIASES.get(model_arg.strip().lower(), model_arg.strip())
    root = DATA_ROOT / key
    cand = root / "train_pool"
    if cand.is_dir():
        return key, cand, root
    raw = Path(model_arg)
    if (raw / "train_pool").is_dir():
        return raw.name, (raw / "train_pool").resolve(), raw.resolve()
    if raw.is_dir():
        return raw.parent.name, raw.resolve(), raw.parent.resolve()
    raise SystemExit(f"未找到激活数据目录: {cand}")


def load_router_weights(model_root: Path) -> Dict[int, np.ndarray]:
    """加载 router_weights.npz，返回 {layer_id: [E, D] float32}。"""
    rw_path = model_root / "router_weights.npz"
    if not rw_path.is_file():
        return {}
    with np.load(rw_path) as z:
        layers = [int(x) for x in z["layers"]]
        gw = z["gate_weights"].astype(np.float32)  # [L, E, D]
    return {lv: gw[i] for i, lv in enumerate(layers)}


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


def load_layer_pair_sequences(
    paths: Sequence[Path],
    src_layer_pos: int,
    tgt_layer_pos: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]], np.ndarray]:
    """一次读取源层输入 (h, z) 与目标层监督 (tgt_z, tgt_decode_topk) 到连续数组。"""
    src_h_list, src_z_list, tgt_z_list, topk_list = [], [], [], []
    spans: List[Tuple[int, int, int]] = []
    offset = 0
    for p in paths:
        with np.load(p) as z:
            sh = z["hidden_states"][src_layer_pos]           # [P_tail + T, D]
            sz = z["router_logits"][src_layer_pos]           # [P_tail + T, E]
            tz = sz if src_layer_pos == tgt_layer_pos else z["router_logits"][tgt_layer_pos]
            dec_idx = z["decode_topk_idx"][tgt_layer_pos]    # [T, k]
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成严格因果、无跨请求越界的样本索引。

    对每个合法观测位置 obs（全局序列下标）：
    - `prev_obs`: 同请求内上一步下标（若 obs 是请求首元素则复用 obs 且 `has_prev=False`）
    - `tgt_seq_start`: 目标窗口起点 (obs + d_min) 的全局序列下标
    - `tgt_dec_start`: 目标窗口起点在 decode_topk 数组中的下标（保证窗口 [d_min..d_max] 全部落在解码阶段）
    """
    obs_list, prev_list, has_prev_list = [], [], []
    tgt_seq_list, tgt_dec_list = [], []
    dec_offset = 0
    for seq_offset, p_tail, T in spans:
        win_len = d_max - d_min + 1
        if T < win_len:
            dec_offset += T
            continue
        for t_start in range(0, T - win_len + 1):
            rel_tgt_start = p_tail + t_start
            rel_obs = rel_tgt_start - d_min
            if rel_obs >= 0:
                obs_list.append(seq_offset + rel_obs)
                if rel_obs >= 1:
                    prev_list.append(seq_offset + rel_obs - 1)
                    has_prev_list.append(True)
                else:
                    prev_list.append(seq_offset + rel_obs)
                    has_prev_list.append(False)
                tgt_seq_list.append(seq_offset + rel_tgt_start)
                tgt_dec_list.append(dec_offset + t_start)
        dec_offset += T

    return (
        np.array(obs_list, dtype=np.int64),
        np.array(prev_list, dtype=np.int64),
        np.array(has_prev_list, dtype=np.bool_),
        np.array(tgt_seq_list, dtype=np.int64),
        np.array(tgt_dec_list, dtype=np.int64),
    )


def precompute_topk_onehot(z_seq: torch.Tensor, k: int) -> torch.Tensor:
    """将全序列 router_logits [N, E] 预先转为 Top-k multi-hot (fp16)，显存占用极小。"""
    top_idx = torch.topk(z_seq.float(), k=k, dim=-1).indices
    oh = torch.zeros(z_seq.shape, dtype=torch.float16, device=z_seq.device)
    oh.scatter_(1, top_idx, 1.0)
    return oh


class PrefetchMLP(nn.Module):
    """轻量级残差热启动 MLP 预取预测器（借鉴 Edge0 残差热启动 + 历史一步 one-hot）。

    输出 = W_skip(h_t) + MLP([h_t, z_t, prev_onehot])
    - W_skip 用目标层真实 Router 权重初始化（warm-start），MLP 末层零初始化；
    - 固定轻量参数量（D=2048, E=64, mlp_dim=256 时约 705K）。
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        mlp_dim: int = 256,
        dropout: float = 0.2,
        init_router_weight: Optional[np.ndarray] = None,
    ):
        super().__init__()
        in_dim = hidden_size + 2 * num_experts  # h_t + z_t + prev_onehot
        self.fc1 = nn.Linear(in_dim, mlp_dim)
        self.norm = nn.LayerNorm(mlp_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(mlp_dim, num_experts)
        # 末层零初始化：使训练起点严格等价于真实 Router 直接打分，再平滑学习跨步残差
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        self.skip = nn.Linear(hidden_size, num_experts, bias=False)
        if init_router_weight is not None:
            with torch.no_grad():
                self.skip.weight.copy_(torch.from_numpy(init_router_weight))
        else:
            nn.init.zeros_(self.skip.weight)

    def forward(self, h: torch.Tensor, z: torch.Tensor, prev_oh: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h, z, prev_oh], dim=-1)
        delta = self.fc2(self.drop(self.act(self.norm(self.fc1(x)))))
        return self.skip(h) + delta


def build_window_multihot(
    topk_seq: torch.Tensor,
    dec_start: torch.Tensor,
    win_len: int,
    num_experts: int,
) -> torch.Tensor:
    """构造未来窗口 [dec_start .. dec_start + win_len - 1] 的专家活跃并集 multi-hot [B, E]。"""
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
    """单步任务：KL + 加权 BCE；窗口任务：纯加权多标签 BCE。"""
    bce = F.binary_cross_entropy_with_logits(pred_logits, target_multihot, pos_weight=pos_weight)
    if target_logits is None:
        return bce
    log_p = F.log_softmax(pred_logits, dim=-1)
    q = F.softmax(target_logits, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean")
    return kl + bce_weight * bce


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_h: torch.Tensor,
    val_z: torch.Tensor,
    val_oh: torch.Tensor,
    val_tgt_z: torch.Tensor,
    val_topk: torch.Tensor,
    obs_idx: torch.Tensor,
    prev_idx: torch.Tensor,
    has_prev: torch.Tensor,
    tgt_seq_idx: torch.Tensor,
    tgt_dec_idx: torch.Tensor,
    d_min: int,
    d_max: int,
    k: int,
    pos_weight: torch.Tensor,
    batch_size: int,
    bce_weight: float,
) -> Dict[str, float]:
    model.eval()
    n = obs_idx.shape[0]
    E = val_z.shape[-1]
    win_len = d_max - d_min + 1
    is_single = (win_len == 1)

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
        b_prev = prev_idx[start:end]
        b_hp = has_prev[start:end].unsqueeze(-1)
        b_tseq = tgt_seq_idx[start:end]
        b_tdec = tgt_dec_idx[start:end]

        h_in = val_h[b_obs].float()
        z_in = val_z[b_obs].float()
        prev_in = val_oh[b_prev].float() * b_hp.float()

        tgt_mh = build_window_multihot(val_topk, b_tdec, win_len, E)
        tgt_z = val_tgt_z[b_tseq].float() if is_single else None

        pred = model(h_in, z_in, prev_in)
        loss = compute_loss(pred, tgt_mh, pos_weight=pos_weight, target_logits=tgt_z, bce_weight=bce_weight)
        total_loss += float(loss.item()) * (end - start)

        pred_top = torch.topk(pred, k=max_b, dim=-1).indices  # [B, max_b]
        hit_flags = tgt_mh.gather(1, pred_top)                # [B, max_b] in {0, 1}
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型简称 (deepseek | qwen) 或数据目录名")
    ap.add_argument("--layers", nargs="+", default=["1", "13", "26"], help="目标 MoE 层号列表，或传 all 跑全部层")
    ap.add_argument("--src-layer", type=int, default=-1, help="可选：固定使用某层的激活作为输入（如 26 预测 1）；默认 -1 表示同层")
    ap.add_argument("--tasks", nargs="+", default=["1", "2-4"], help="预测任务跨度列表（如 1 表示 t+1，2-4 表示未来窗口 [t+2,t+4]）")
    ap.add_argument("--mlp-dim", type=int, default=256, help="MLP 隐藏层宽度")
    ap.add_argument("--dropout", type=float, default=0.2, help="Dropout 比例（默认 0.2）")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    ap.add_argument("--no-warm-start", action="store_true", help="关闭 router_weights 残差热启动（用于消融对照）")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例（默认 0.2 -> 1200 train / 300 val）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true", help="仅加载已保存权重做验证集诊断，不重新训练")
    ap.add_argument("--out", default="", help="输出目录（默认 result/prefetch_predictor/<模型名>）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name, train_pool_dir, model_root = resolve_data_dir(args.model)
    npz_paths = sorted(p for p in train_pool_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not npz_paths:
        raise SystemExit(f"目录为空: {train_pool_dir}")

    meta = load_meta(train_pool_dir)
    all_layers, D, E, k = inspect_first_trace(npz_paths[0])
    router_weights = {} if args.no_warm_start else load_router_weights(model_root)

    if len(args.layers) == 1 and args.layers[0].lower() == "all":
        target_layers = list(all_layers)
    else:
        target_layers = [int(x) for x in args.layers]
        for lv in target_layers:
            if lv not in all_layers:
                raise SystemExit(f"层号 {lv} 不在该模型的 MoE 层列表中: {all_layers}")

    if args.src_layer != -1 and args.src_layer not in all_layers:
        raise SystemExit(f"--src-layer {args.src_layer} 不在该模型的 MoE 层列表中: {all_layers}")

    parsed_tasks = [parse_task(s) for s in args.tasks]
    train_paths, val_paths = stratified_split(npz_paths, meta, args.val_ratio, args.seed)
    out_dir = Path(args.out) if args.out else (RESULT_ROOT / model_name)
    ckpt_dir = out_dir / "checkpoints_v2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tty = sys.stdout.isatty()

    mode_label = "仅评估 (--eval-only)" if args.eval_only else "训练 + 验证"
    warm_label = "关闭" if args.no_warm_start else ("开启 (router_weights.npz)" if router_weights else "未找到文件")
    src_desc = f"固定 Layer {args.src_layer}" if args.src_layer != -1 else "同层 (src == tgt)"

    print(f"\n{C_BOLD}{C_BLUE}{'=' * 104}{C_RESET}")
    print(f"{C_BOLD}  MoE 长短程预取 MLP [{mode_label}]  |  模型: {model_name}{C_RESET}")
    print(f"{C_BLUE}{'=' * 104}{C_RESET}")
    print(f"  设备: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"  数据: 共 {len(npz_paths)} 条请求 -> Train {len(train_paths)} 条 | Val {len(val_paths)} 条 (按类别分层)")
    print(f"  配置: D={D}, E={E}, Top-k={k} | 目标层: {target_layers} | 输入源: {src_desc} | 任务: {args.tasks}")
    print(f"  结构: mlp_dim={args.mlp_dim}, dropout={args.dropout}, lr={args.lr}, wd={args.weight_decay} | 残差热启动: {warm_label}")
    print(f"{C_BLUE}{'-' * 104}{C_RESET}\n")

    summary_rows: List[Dict] = []

    for tgt_layer_id in target_layers:
        src_layer_id = tgt_layer_id if args.src_layer == -1 else args.src_layer
        src_pos = all_layers.index(src_layer_id)
        tgt_pos = all_layers.index(tgt_layer_id)

        t_load = time.monotonic()
        pair_tag = f"L{tgt_layer_id:02d}" if src_layer_id == tgt_layer_id else f"L{src_layer_id:02d}->L{tgt_layer_id:02d}"
        print(f"{C_BOLD}▶ 正在加载 {pair_tag} 激活数据到显存...{C_RESET}", end=" ", flush=True)

        va_h_np, va_z_np, va_tz_np, va_spans, va_topk_np = load_layer_pair_sequences(val_paths, src_pos, tgt_pos)
        va_h = torch.from_numpy(va_h_np).to(device)
        va_z = torch.from_numpy(va_z_np).to(device)
        va_tz = va_z if src_pos == tgt_pos else torch.from_numpy(va_tz_np).to(device)
        va_oh = precompute_topk_onehot(va_z, k=k)
        va_topk = torch.from_numpy(va_topk_np).to(device)

        if not args.eval_only:
            tr_h_np, tr_z_np, tr_tz_np, tr_spans, tr_topk_np = load_layer_pair_sequences(train_paths, src_pos, tgt_pos)
            tr_h = torch.from_numpy(tr_h_np).to(device)
            tr_z = torch.from_numpy(tr_z_np).to(device)
            tr_tz = tr_z if src_pos == tgt_pos else torch.from_numpy(tr_tz_np).to(device)
            tr_oh = precompute_topk_onehot(tr_z, k=k)
            tr_topk = torch.from_numpy(tr_topk_np).to(device)
            print(f"完成 ({time.monotonic() - t_load:.1f}s | Train {tr_topk.shape[0]:,} tokens, Val {va_topk.shape[0]:,} tokens)")
        else:
            print(f"完成 ({time.monotonic() - t_load:.1f}s | Val {va_topk.shape[0]:,} tokens)")

        # 仅当源层与目标层一致（或用户开启热启动）时，用目标层真实 Router 权重热启动残差支路
        init_rw = router_weights.get(tgt_layer_id) if (router_weights and src_layer_id == tgt_layer_id) else None

        for d_min, d_max, task_tag in parsed_tasks:
            win_len = d_max - d_min + 1
            is_single = (win_len == 1)
            task_disp = f"t+{d_min}" if is_single else f"[t+{d_min}, t+{d_max}]"

            va_obs, va_prev, va_hp, va_tseq, va_tdec = build_task_indices(va_spans, d_min, d_max)
            va_obs_t = torch.from_numpy(va_obs).to(device)
            va_prev_t = torch.from_numpy(va_prev).to(device)
            va_hp_t = torch.from_numpy(va_hp).to(device)
            va_tseq_t = torch.from_numpy(va_tseq).to(device)
            va_tdec_t = torch.from_numpy(va_tdec).to(device)

            # 按窗口内实际平均激活专家数自动平衡 BCE 正样本权重
            sample_dec = va_tdec_t[: min(8192, va_tdec_t.shape[0])]
            avg_pos = float(build_window_multihot(va_topk, sample_dec, win_len, E).sum(dim=-1).mean().item())
            pos_w = torch.tensor((E - avg_pos) / max(avg_pos, 1.0), device=device, dtype=torch.float32)

            ckpt_name = f"mlp_{pair_tag.replace('->', '_to_')}_{task_tag}.pt"
            ckpt_path = ckpt_dir / ckpt_name

            if args.eval_only:
                if not ckpt_path.is_file():
                    raise SystemExit(f"未找到已保存权重: {ckpt_path}")
                ckpt = torch.load(ckpt_path, map_location=device)
                net = PrefetchMLP(
                    hidden_size=int(ckpt["hidden_size"]),
                    num_experts=int(ckpt["num_experts"]),
                    mlp_dim=int(ckpt["mlp_dim"]),
                    dropout=float(ckpt.get("dropout", 0.2)),
                ).to(device)
                net.load_state_dict(ckpt["state_dict"])
                n_params = sum(p.numel() for p in net.parameters())
                best_metrics = evaluate(
                    net, va_h, va_z, va_oh, va_tz, va_topk,
                    va_obs_t, va_prev_t, va_hp_t, va_tseq_t, va_tdec_t,
                    d_min=d_min, d_max=d_max, k=k, pos_weight=pos_w,
                    batch_size=args.batch_size, bce_weight=args.bce_weight,
                )
                best_epoch = -1
                print(
                    f"  [{pair_tag} | {task_disp} | 均活跃={best_metrics['avg_active']:.1f}] "
                    f"P@1={C_GREEN}{best_metrics['p1']:5.2%}{C_RESET} | "
                    f"P@2={best_metrics['p2']:5.2%} | P@3={C_GREEN}{best_metrics['p3']:5.2%}{C_RESET} | "
                    f"P@{k}={best_metrics['pk']:5.2%} | R@{2*k}={best_metrics['r2k']:5.2%}"
                )
            else:
                tr_obs, tr_prev, tr_hp, tr_tseq, tr_tdec = build_task_indices(tr_spans, d_min, d_max)
                tr_obs_t = torch.from_numpy(tr_obs).to(device)
                tr_prev_t = torch.from_numpy(tr_prev).to(device)
                tr_hp_t = torch.from_numpy(tr_hp).to(device)
                tr_tseq_t = torch.from_numpy(tr_tseq).to(device)
                tr_tdec_t = torch.from_numpy(tr_tdec).to(device)

                net = PrefetchMLP(
                    hidden_size=D,
                    num_experts=E,
                    mlp_dim=args.mlp_dim,
                    dropout=args.dropout,
                    init_router_weight=init_rw,
                ).to(device)
                n_params = sum(p.numel() for p in net.parameters())
                opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

                warm_flag = "热启动" if init_rw is not None else "零初始化"
                print(
                    f"\n{C_BOLD}  [{pair_tag} | 目标 {task_disp} | 窗口均活跃={avg_pos:.1f} 专家 | "
                    f"参数量={n_params / 1e3:.1f}K | {warm_flag}]{C_RESET}"
                )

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
                        prev_in = tr_oh[tr_prev_t[idx]].float() * tr_hp_t[idx].unsqueeze(-1).float()

                        tgt_mh = build_window_multihot(tr_topk, tr_tdec_t[idx], win_len, E)
                        tgt_z = tr_tz[tr_tseq_t[idx]].float() if is_single else None

                        opt.zero_grad(set_to_none=True)
                        pred = net(h_in, z_in, prev_in)
                        loss = compute_loss(
                            pred, tgt_mh, pos_weight=pos_w,
                            target_logits=tgt_z, bce_weight=args.bce_weight,
                        )
                        loss.backward()
                        opt.step()
                        epoch_loss += float(loss.item()) * idx.shape[0]

                    sched.step()
                    train_loss = epoch_loss / n_train
                    val_metrics = evaluate(
                        net, va_h, va_z, va_oh, va_tz, va_topk,
                        va_obs_t, va_prev_t, va_hp_t, va_tseq_t, va_tdec_t,
                        d_min=d_min, d_max=d_max, k=k, pos_weight=pos_w,
                        batch_size=args.batch_size, bce_weight=args.bce_weight,
                    )

                    is_best = val_metrics["val_loss"] < best_val
                    if is_best:
                        best_val = val_metrics["val_loss"]
                        best_metrics = dict(val_metrics)
                        best_epoch = epoch
                        torch.save(
                            {
                                "model_name": model_name,
                                "src_layer": src_layer_id,
                                "tgt_layer": tgt_layer_id,
                                "d_min": d_min,
                                "d_max": d_max,
                                "hidden_size": D,
                                "num_experts": E,
                                "top_k": k,
                                "mlp_dim": args.mlp_dim,
                                "dropout": args.dropout,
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
                "src_layer": src_layer_id,
                "tgt_layer": tgt_layer_id,
                "task": task_disp,
                "avg_active": round(best_metrics["avg_active"], 2),
                "params_k": round(n_params / 1e3, 1),
                "best_epoch": best_epoch,
                "val_loss": round(best_metrics["val_loss"], 5),
                "P@1": round(best_metrics["p1"], 5),
                "P@2": round(best_metrics["p2"], 5),
                "P@3": round(best_metrics["p3"], 5),
                f"P@{k}": round(best_metrics["pk"], 5),
                f"R@{k}": round(best_metrics["r1k"], 5),
                f"R@{2*k}": round(best_metrics["r2k"], 5),
                f"R@{3*k}": round(best_metrics["r3k"], 5),
            })

        if not args.eval_only:
            del tr_h, tr_z, tr_tz, tr_oh, tr_topk
        del va_h, va_z, va_tz, va_oh, va_topk
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print()

    suffix = "eval_v2.csv" if args.eval_only else "summary_v2.csv"
    csv_path = out_dir / suffix
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        wr.writeheader()
        wr.writerows(summary_rows)

    print(f"{C_BOLD}{C_BLUE}{'=' * 116}{C_RESET}")
    print(f"{C_BOLD}  验证集最终结果汇总 ({model_name}){C_RESET}")
    print(f"{C_BLUE}{'-' * 116}{C_RESET}")
    print(
        f"  {'源->目标':>8} | {'预测目标':>10} | {'均活跃':>6} | {'BestEp':>6} | {'ValLoss':>7} | "
        f"{'P@1':>7} | {'P@2':>7} | {'P@3':>7} | {f'P@{k}':>7} | {f'R@{k}':>7} | {f'R@{2*k}':>7}"
    )
    print(f"  {'-' * 112}")
    for r in summary_rows:
        pair = f"L{r['tgt_layer']:02d}" if r["src_layer"] == r["tgt_layer"] else f"L{r['src_layer']:02d}->L{r['tgt_layer']:02d}"
        print(
            f"  {pair:>8} | {r['task']:>10} | {r['avg_active']:>6.1f} | {r['best_epoch']:>6} | {r['val_loss']:>7.4f} | "
            f"{r['P@1']:>6.2%} | {r['P@2']:>6.2%} | {r['P@3']:>6.2%} | {r[f'P@{k}']:>6.2%} | "
            f"{r[f'R@{k}']:>6.2%} | {r[f'R@{2*k}']:>6.2%}"
        )
    print(f"{C_BLUE}{'=' * 116}{C_RESET}")
    print(f"  结果表已保存 -> {csv_path}")
    if not args.eval_only:
        print(f"  模型权重已保存 -> {ckpt_dir}")
    print()


if __name__ == "__main__":
    main()
