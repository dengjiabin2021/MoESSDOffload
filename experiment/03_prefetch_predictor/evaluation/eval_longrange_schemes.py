"""实验三（长程预取方案 1 [独立 d2/d3/d4] vs 方案 2 [共享分步多头 ms234] vs 直接窗口 [t+2,t+4] 严格同口径测试集评估）：

独立新建脚本，绝不修改或覆盖原 eval_test.py 及任何已有结果表。
所有输出 CSV 均带层标识后缀（如 `_L01_13_26.csv`），不同批次评估互不覆盖。

严格遵循“训练目标与评估目标同口径”原则，在 400 条独立测试集 (test_set) 上输出两张对比表：
1. 表 1（单步精确口径：t+1, t+2, t+3, t+4，每步真实活跃固定 = k）：
   - t+1：现有单步 d=1 MLP（作为距离衰减起点参照）
   - t+2：方案 1 独立单步 d=2 MLP  vs  方案 2 ms234 拆出的 t+2 子头
   - t+3：方案 1 独立单步 d=3 MLP  vs  方案 2 ms234 拆出的 t+3 子头
   - t+4：方案 1 独立单步 d=4 MLP  vs  方案 2 ms234 拆出的 t+4 子头
2. 表 2（未来窗口并集口径：[t+2, t+4]，真实活跃为 3 步专家并集）：
   - 现有：直接窗口 [t+2, t+4] MLP（单头直接预测 3 步并集，557.9K 参数）
   - 方案 1 合并：独立 d2 + d3 + d4 三头合并（概率并集 / 三步取最大，3×557.9K 参数）
   - 方案 2 合并：共享骨干 ms234 三子头合并（概率并集 / 三步取最大，590.8K 参数）

用法示例（在项目根目录下执行）：
  CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/evaluation/eval_longrange_schemes.py \
    --model deepseek --layers 1 13 26 --src-mode hybrid
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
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
C_GREEN = "\033[32m"
C_BLUE = "\033[34m"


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
    raise SystemExit(f"未找到测试集数据目录: {cand}")


def inspect_first_trace(npz_path: Path) -> Tuple[List[int], int, int, int]:
    with np.load(npz_path) as z:
        layers = [int(x) for x in z["layers"]]
        D = int(z["hidden_states"].shape[2])
        E = int(z["router_logits"].shape[2])
        k = int(z["decode_topk_idx"].shape[2])
    return layers, D, E, k


def load_layer_sequences(
    paths: Sequence[Path],
    src_layer_pos: int,
    tgt_layer_pos: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    src_h_list, src_z_list, topk_list = [], [], []
    spans: List[Tuple[int, int, int]] = []
    offset = 0

    for p in paths:
        with np.load(p) as z:
            sh = z["hidden_states"][src_layer_pos]
            sz = z["router_logits"][src_layer_pos]
            dec_idx = z["decode_topk_idx"][tgt_layer_pos]
            p_tail = int(z["prefill_tail_len"])
            T = int(dec_idx.shape[0])
        if T == 0:
            continue
        src_h_list.append(sh)
        src_z_list.append(sz)
        topk_list.append(dec_idx)
        spans.append((offset, p_tail, T))
        offset += sh.shape[0]

    return (
        np.concatenate(src_h_list, axis=0),
        np.concatenate(src_z_list, axis=0),
        np.concatenate(topk_list, axis=0),
        spans,
    )


def build_task_indices(
    spans: Sequence[Tuple[int, int, int]],
    d_min: int,
    d_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    obs_list, tgt_dec_list = [], []
    dec_offset = 0
    win_len = d_max - d_min + 1
    for seq_offset, p_tail, T in spans:
        if T >= win_len:
            for t_start in range(0, T - win_len + 1):
                rel_tgt_start = p_tail + t_start
                rel_obs = rel_tgt_start - d_min
                if rel_obs >= 0:
                    obs_list.append(seq_offset + rel_obs)
                    tgt_dec_list.append(dec_offset + t_start)
        dec_offset += T
    return np.array(obs_list, dtype=np.int64), np.array(tgt_dec_list, dtype=np.int64)


class SingleStepPrefetchMLP(nn.Module):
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


def load_single_mlp(ckpt_path: Path, device: torch.device) -> Tuple[SingleStepPrefetchMLP, float]:
    ckpt = torch.load(ckpt_path, map_location=device)
    net = SingleStepPrefetchMLP(
        hidden_size=int(ckpt["hidden_size"]),
        num_experts=int(ckpt["num_experts"]),
        mlp_dim=int(ckpt["mlp_dim"]),
        dropout=float(ckpt.get("dropout", 0.2)),
    ).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    default_pw = (int(ckpt["num_experts"]) - int(ckpt["top_k"])) / max(int(ckpt["top_k"]), 1)
    pos_w = float(ckpt.get("pos_weight", default_pw))
    return net, math.log(pos_w)


def load_multistep_mlp(ckpt_path: Path, device: torch.device) -> Tuple[MultiStepPrefetchMLP, float]:
    ckpt = torch.load(ckpt_path, map_location=device)
    net = MultiStepPrefetchMLP(
        hidden_size=int(ckpt["hidden_size"]),
        num_experts=int(ckpt["num_experts"]),
        num_steps=int(ckpt.get("num_steps", 3)),
        mlp_dim=int(ckpt["mlp_dim"]),
        dropout=float(ckpt.get("dropout", 0.2)),
    ).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    default_pw = (int(ckpt["num_experts"]) - int(ckpt["top_k"])) / max(int(ckpt["top_k"]), 1)
    pos_w = float(ckpt.get("pos_weight", default_pw))
    return net, math.log(pos_w)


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


@torch.no_grad()
def eval_score_fn(
    scores_fn,
    n_samples: int,
    topk_seq: torch.Tensor,
    obs_idx: torch.Tensor,
    tdec_idx: torch.Tensor,
    win_len: int,
    num_experts: int,
    k: int,
    batch_size: int,
) -> Dict[str, float]:
    prec_ks = (1, 2, 3, k)
    recall_ks = (k, 2 * k, 3 * k)
    max_b = max(max(prec_ks), max(recall_ks))
    prec_hits = {b: 0 for b in prec_ks}
    recall_hits = {b: 0 for b in recall_ks}
    total_active = 0

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        b_obs = obs_idx[start:end]
        b_tdec = tdec_idx[start:end]

        tgt_mh = build_window_multihot(topk_seq, b_tdec, win_len, num_experts)
        scores = scores_fn(b_obs)

        pred_top = torch.topk(scores, k=max_b, dim=-1).indices
        hit_flags = tgt_mh.gather(1, pred_top)
        for b in prec_ks:
            prec_hits[b] += int(hit_flags[:, :b].sum().item())
        for b in recall_ks:
            recall_hits[b] += int(hit_flags[:, :b].sum().item())
        total_active += int(tgt_mh.sum().item())

    return {
        "tokens": n_samples,
        "avg_active": total_active / max(n_samples, 1),
        "p1": prec_hits[1] / max(n_samples * 1, 1),
        "p2": prec_hits[2] / max(n_samples * 2, 1),
        "p3": prec_hits[3] / max(n_samples * 3, 1),
        "pk": prec_hits[k] / max(n_samples * k, 1),
        "r1k": recall_hits[k] / max(total_active, 1),
        "r2k": recall_hits[2 * k] / max(total_active, 1),
        "r3k": recall_hits[3 * k] / max(total_active, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型简称 (deepseek | qwen) 或数据目录名")
    ap.add_argument("--split", default="test_set", help="测试集子目录名（默认 test_set）")
    ap.add_argument("--layers", nargs="+", default=["1", "13", "26"], help="评估层号列表（默认 1 13 26）")
    ap.add_argument("--src-mode", choices=["same", "prev", "hybrid"], default="hybrid")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--base-ckpt-dir", default="", help="原有 d1/w2_4 权重目录（默认自动定位）")
    ap.add_argument("--scheme-dir", default="", help="新建方案1/方案2 根目录（默认自动定位）")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name, test_dir = resolve_test_dir(args.model, args.split)
    npz_paths = sorted(p for p in test_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not npz_paths:
        raise SystemExit(f"测试集目录为空: {test_dir}")

    all_layers, D, E, k = inspect_first_trace(npz_paths[0])

    if len(args.layers) == 1 and args.layers[0].lower() == "all":
        target_layers = list(all_layers)
        layer_tag = f"all{len(target_layers)}L"
    else:
        target_layers = [int(x) for x in args.layers]
        for lv in target_layers:
            if lv not in all_layers:
                raise SystemExit(f"层号 {lv} 不在该模型的 MoE 层列表中: {all_layers}")
        layer_tag = "L" + "_".join(f"{lv:02d}" for lv in target_layers)

    base_ckpt_dir = (
        Path(args.base_ckpt_dir)
        if args.base_ckpt_dir
        else (RESULT_ROOT / model_name / f"checkpoints_{args.src_mode}")
    )
    scheme_root = (
        Path(args.scheme_dir)
        if args.scheme_dir
        else (RESULT_ROOT / model_name / f"longrange_schemes_{args.src_mode}")
    )
    scheme_root.mkdir(parents=True, exist_ok=True)

    print(f"\n{C_BOLD}{C_BLUE}{'=' * 118}{C_RESET}")
    print(f"{C_BOLD}  长程预取方案严格同口径评估 (单步 t+1..t+4 拆解对比  &  窗口 [t+2,t+4] 合并对比) | {model_name}{C_RESET}")
    print(f"{C_BLUE}{'=' * 118}{C_RESET}")
    print(f"  测试集: {len(npz_paths)} 条 | 评估层: {target_layers} | 源层模式: {args.src_mode}")
    print(f"  原有权重目录 (只读): {base_ckpt_dir}")
    print(f"  新方案目录   (隔离): {scheme_root}")
    print(f"{C_BLUE}{'-' * 118}{C_RESET}\n")

    step_rows: List[Dict] = []
    win_rows: List[Dict] = []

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

        t0 = time.monotonic()
        print(f"{C_BOLD}▶ 正在加载 {pair_tag} 测试集激活数据...{C_RESET}", end=" ", flush=True)
        sh_np, sz_np, topk_np, spans = load_layer_sequences(npz_paths, src_pos, tgt_pos)
        sh = torch.from_numpy(sh_np).to(device)
        sz = torch.from_numpy(sz_np).to(device)
        topk = torch.from_numpy(topk_np).to(device)
        print(f"完成 ({time.monotonic() - t0:.1f}s | Decode {topk.shape[0]:,} tokens)")

        ckpt_d1 = base_ckpt_dir / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_d1.pt"
        ckpt_w24 = base_ckpt_dir / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_w2_4.pt"
        ckpt_d2 = scheme_root / "checkpoints_d2" / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_d2.pt"
        ckpt_d3 = scheme_root / "checkpoints_d3" / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_d3.pt"
        ckpt_d4 = scheme_root / "checkpoints_d4" / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_d4.pt"
        ckpt_ms = scheme_root / "checkpoints_ms234" / f"mlp_L{src_layer_id:02d}_to_L{tgt_layer_id:02d}_ms2_3_4.pt"

        for req_p in (ckpt_d1, ckpt_w24, ckpt_d2, ckpt_d3, ckpt_d4, ckpt_ms):
            if not req_p.is_file():
                raise SystemExit(f"缺少权重文件: {req_p}")

        net_d1, _ = load_single_mlp(ckpt_d1, device)
        net_w24, _ = load_single_mlp(ckpt_w24, device)
        net_d2, log_pw2 = load_single_mlp(ckpt_d2, device)
        net_d3, log_pw3 = load_single_mlp(ckpt_d3, device)
        net_d4, log_pw4 = load_single_mlp(ckpt_d4, device)
        net_ms, log_pw_ms = load_multistep_mlp(ckpt_ms, device)

        fn_d1 = lambda idx: net_d1(sh[idx].float(), sz[idx].float())
        fn_d2 = lambda idx: net_d2(sh[idx].float(), sz[idx].float())
        fn_d3 = lambda idx: net_d3(sh[idx].float(), sz[idx].float())
        fn_d4 = lambda idx: net_d4(sh[idx].float(), sz[idx].float())
        fn_w24 = lambda idx: net_w24(sh[idx].float(), sz[idx].float())
        fn_ms_step = lambda step_i: (lambda idx: net_ms(sh[idx].float(), sz[idx].float())[:, step_i, :])

        # ---- 1) 单步精确口径对比 (t+1, t+2, t+3, t+4) ----
        indep_step_fns = {1: fn_d1, 2: fn_d2, 3: fn_d3, 4: fn_d4}
        for d_step in (1, 2, 3, 4):
            obs_s, tdec_s = build_task_indices(spans, d_step, d_step)
            obs_s_t = torch.from_numpy(obs_s).to(device)
            tdec_s_t = torch.from_numpy(tdec_s).to(device)
            ns = obs_s_t.shape[0]

            if d_step == 1:
                cands = [("现有: 独立单步 d=1 (557.9K)", fn_d1)]
            else:
                cands = [
                    (f"方案1: 独立单步 d={d_step} (557.9K)", indep_step_fns[d_step]),
                    (f"方案2: ms234 拆出 t+{d_step} (共590.8K)", fn_ms_step(d_step - 2)),
                ]
            for m_name, fn in cands:
                res = eval_score_fn(fn, ns, topk, obs_s_t, tdec_s_t, 1, E, k, args.batch_size)
                step_rows.append(
                    {
                        "pair": pair_tag,
                        "src_layer": src_layer_id,
                        "tgt_layer": tgt_layer_id,
                        "target": f"t+{d_step}",
                        "method": m_name,
                        **res,
                    }
                )

        # ---- 2) 窗口 [t+2, t+4] 并集同口径对比 ----
        obs_w, tdec_w = build_task_indices(spans, 2, 4)
        obs_w_t = torch.from_numpy(obs_w).to(device)
        tdec_w_t = torch.from_numpy(tdec_w).to(device)
        nw = obs_w_t.shape[0]

        def fn_indep_union(idx):
            h_f, z_f = sh[idx].float(), sz[idx].float()
            return (
                F.softplus(net_d2(h_f, z_f) - log_pw2)
                + F.softplus(net_d3(h_f, z_f) - log_pw3)
                + F.softplus(net_d4(h_f, z_f) - log_pw4)
            )

        def fn_indep_max(idx):
            h_f, z_f = sh[idx].float(), sz[idx].float()
            s2 = net_d2(h_f, z_f) - log_pw2
            s3 = net_d3(h_f, z_f) - log_pw3
            s4 = net_d4(h_f, z_f) - log_pw4
            return torch.stack([s2, s3, s4], dim=1).max(dim=1).values

        def fn_ms_union(idx):
            step_z = net_ms(sh[idx].float(), sz[idx].float())
            return F.softplus(step_z - log_pw_ms).sum(dim=1)

        def fn_ms_max(idx):
            step_z = net_ms(sh[idx].float(), sz[idx].float())
            return (step_z - log_pw_ms).max(dim=1).values

        win_methods = [
            ("现有: 直接窗口 [t+2,t+4] (557.9K)", fn_w24),
            ("方案1合并: 独立 d2+d3+d4 (概率并集)", fn_indep_union),
            ("方案1合并: 独立 d2+d3+d4 (三步取最大)", fn_indep_max),
            ("方案2合并: 共享 ms234 (概率并集)", fn_ms_union),
            ("方案2合并: 共享 ms234 (三步取最大)", fn_ms_max),
        ]
        for m_name, fn in win_methods:
            res = eval_score_fn(fn, nw, topk, obs_w_t, tdec_w_t, 3, E, k, args.batch_size)
            win_rows.append(
                {
                    "pair": pair_tag,
                    "src_layer": src_layer_id,
                    "tgt_layer": tgt_layer_id,
                    "target": "[t+2, t+4]",
                    "method": m_name,
                    **res,
                }
            )

        del sh, sz, topk
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metric_keys = ("avg_active", "p1", "p2", "p3", "pk", "r1k", "r2k", "r3k")

    # =========================================================================
    # 表 1：单步精确口径对比 (t+1, t+2, t+3, t+4) —— 逐层 + 多层平均
    # =========================================================================
    print(f"\n{C_BOLD}{C_BLUE}{'=' * 120}{C_RESET}")
    print(f"{C_BOLD}  表 1：单步精确口径对比 (t+1, t+2, t+3, t+4 | 方案2 拆出各步子头 vs 独立单步头 | 测试集){C_RESET}")
    print(f"{C_BLUE}{'-' * 120}{C_RESET}")
    print(
        f"  {'层':>8} | {'目标步':>5} | {'方法':<32} | {'均活跃':>6} | {'P@1':>7} | {'P@2':>7} | "
        f"{'P@3':>7} | {f'P@{k}(=R@{k})':>11} | {f'R@{2*k}':>7} | {f'R@{3*k}':>7}"
    )
    print(f"  {'-' * 116}")
    last_pair = ""
    for r in step_rows:
        if last_pair and last_pair != r["pair"]:
            print(f"  {'-' * 116}")
        last_pair = r["pair"]
        print(
            f"  {r['pair']:>8} | {r['target']:>5} | {r['method']:<32} | {r['avg_active']:6.1f} | "
            f"{r['p1']:7.2%} | {r['p2']:7.2%} | {r['p3']:7.2%} | "
            f"{r['pk']:11.2%} | {r['r2k']:7.2%} | {r['r3k']:7.2%}"
        )
    print(f"  {'-' * 116}")
    seen_step_keys = []
    for r in step_rows:
        kp = (r["target"], r["method"])
        if kp not in seen_step_keys:
            seen_step_keys.append(kp)
    for tgt_s, m_name in seen_step_keys:
        sub = [r for r in step_rows if r["target"] == tgt_s and r["method"] == m_name]
        avg = {mk: sum(x[mk] for x in sub) / len(sub) for mk in metric_keys}
        print(
            f"  {C_BOLD}{'AVG':>8} | {tgt_s:>5} | {m_name:<32} | {avg['avg_active']:6.1f} | "
            f"{C_GREEN}{avg['p1']:7.2%}{C_RESET}{C_BOLD} | {avg['p2']:7.2%} | "
            f"{C_GREEN}{avg['p3']:7.2%}{C_RESET}{C_BOLD} | {avg['pk']:11.2%} | "
            f"{avg['r2k']:7.2%} | {avg['r3k']:7.2%}{C_RESET}"
        )
    print(f"{C_BLUE}{'=' * 120}{C_RESET}")

    # =========================================================================
    # 表 2：未来窗口 [t+2, t+4] 并集同口径对比 —— 逐层 + 多层平均
    # =========================================================================
    print(f"\n{C_BOLD}{C_BLUE}{'=' * 120}{C_RESET}")
    print(f"{C_BOLD}  表 2：未来窗口 [t+2, t+4] 并集同口径对比 (直接窗口头 vs 独立三头合并 vs 共享多头合并 | 测试集){C_RESET}")
    print(f"{C_BLUE}{'-' * 120}{C_RESET}")
    print(
        f"  {'层':>8} | {'方法':<34} | {'均活跃':>6} | {'P@1':>7} | {'P@2':>7} | "
        f"{'P@3':>7} | {f'P@{k}':>7} | {f'R@{k}':>7} | {f'R@{2*k}':>7} | {f'R@{3*k}':>7}"
    )
    print(f"  {'-' * 116}")
    last_pair = ""
    for r in win_rows:
        if last_pair and last_pair != r["pair"]:
            print(f"  {'-' * 116}")
        last_pair = r["pair"]
        print(
            f"  {r['pair']:>8} | {r['method']:<34} | {r['avg_active']:6.1f} | "
            f"{r['p1']:7.2%} | {r['p2']:7.2%} | {r['p3']:7.2%} | {r['pk']:7.2%} | "
            f"{r['r1k']:7.2%} | {r['r2k']:7.2%} | {r['r3k']:7.2%}"
        )
    print(f"  {'-' * 116}")
    seen_win_methods = []
    for r in win_rows:
        if r["method"] not in seen_win_methods:
            seen_win_methods.append(r["method"])
    for m_name in seen_win_methods:
        sub = [r for r in win_rows if r["method"] == m_name]
        avg = {mk: sum(x[mk] for x in sub) / len(sub) for mk in metric_keys}
        print(
            f"  {C_BOLD}{'AVG':>8} | {m_name:<34} | {avg['avg_active']:6.1f} | "
            f"{C_GREEN}{avg['p1']:7.2%}{C_RESET}{C_BOLD} | {avg['p2']:7.2%} | "
            f"{C_GREEN}{avg['p3']:7.2%}{C_RESET}{C_BOLD} | {avg['pk']:7.2%} | "
            f"{avg['r1k']:7.2%} | {avg['r2k']:7.2%} | {avg['r3k']:7.2%}{C_RESET}"
        )
    print(f"{C_BLUE}{'=' * 120}{C_RESET}\n")

    def dump_csv(stem: str, rows: List[Dict]):
        p = scheme_root / f"{stem}_{layer_tag}.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"  已保存 -> {p}")

    dump_csv("test_single_step_d1_to_d4", step_rows)
    dump_csv("test_window_2_4_schemes", win_rows)
    print()


if __name__ == "__main__":
    main()
