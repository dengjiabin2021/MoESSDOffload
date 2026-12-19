"""DeepSeek 全 26 层 hybrid 长程消融。只训练并用验证集选优，测试集另行手动评估。

在仓库根目录执行 python experiment/03_prefetch_predictor/training/train_longrange_full.py
只读复用 train_longrange_schemes.py 的模型、损失、分层划分及验证函数。
"""
from __future__ import annotations

import argparse
import csv
import json
import math

import numpy as np
import torch

import train_longrange_schemes as lr

MODEL = lr.MODEL_ALIASES["deepseek"]
DATA = lr.DATA_ROOT / MODEL
RUN = lr.RESULT_ROOT / MODEL / "longrange_full_hybrid"
LAYERS = list(range(1, 27))
SCHEMES = {"d2": [2], "d3": [3], "d4": [4], "ms234": [2, 3, 4]}
D, E, K = 2048, 64, 6
SEED = 42
POS_WEIGHT = (E - K) / K


def traces(split):
    folder = DATA / split
    paths = sorted(p for p in folder.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not paths:
        raise SystemExit(f"未找到激活文件 {folder}")
    if lr.inspect_first_trace(paths[0]) != (LAYERS, D, E, K):
        raise ValueError(f"{folder} 需要 DeepSeek 1..26 层、D=2048、E=64、k=6")
    return paths


def source(target):
    return 26 if target == 1 else target


def checkpoint(target, name):
    if name not in SCHEMES:
        raise ValueError(f"训练目录仅接受 d2、d3、d4 和 ms234，收到 {name}")
    folder = RUN / f"checkpoints_{name}"
    suffix = "ms2_3_4" if name == "ms234" else name
    return folder / f"mlp_L{source(target):02d}_to_L{target:02d}_{suffix}.pt"


class LayerData:
    """只保留本层切片，避免 NumPy 视图引用整份 26 层激活。"""

    def __init__(self, paths, target, device, meta=None):
        src, tgt = source(target) - 1, target - 1
        hs, zs, labels, ids = [], [], [], []
        self.spans, self.categories = [], []
        offset = 0
        for p in paths:
            with np.load(p) as z:
                if z["layers"].tolist() != LAYERS:
                    raise ValueError(f"层序不一致 {p}")
                tail = int(z["prefill_tail_len"])
                top = z["decode_topk_idx"][tgt].copy()
                n = len(top)
                if n == 0:
                    continue
                h = z["hidden_states"][src].copy()
                logits = z["router_logits"]
                if (h.shape != (tail + n, D) or logits.shape != (26, tail + n, E)
                        or top.shape != (n, K) or top.min() < 0 or top.max() >= E):
                    raise ValueError(f"激活或标签形状、专家编号异常 {p}")
                hs.append(h)
                zs.append(logits[src].copy())
                if src != tgt:
                    labels.append(logits[tgt].copy())
                ids.append(top)
            self.spans.append((offset, tail, n))
            offset += tail + n
            if meta is not None:
                fallback = p.stem.removeprefix("test-").split("-")[0]
                self.categories.append(meta.get(p.stem, {}).get("category", fallback))
        if not self.spans:
            raise ValueError("没有有效 decode 样本")

        def tensor(parts):
            return torch.from_numpy(np.concatenate(parts)).to(device)

        self.h, self.z, self.top = tensor(hs), tensor(zs), tensor(ids)
        self.tz = self.z if src == tgt else tensor(labels)

    def indices(self, first, last):
        arrays = lr.build_task_indices(self.spans, first, last)
        if not len(arrays[0]):
            raise ValueError(f"没有可用的 [{first},{last}] 样本")
        return tuple(torch.from_numpy(x).to(self.h.device) for x in arrays)


def fit(name, target, train, val, args):
    steps = SCHEMES[name]
    multi = len(steps) > 1
    device = train.h.device
    torch.manual_seed(SEED)
    model_cls = lr.MultiStepPrefetchMLP if multi else lr.SingleStepPrefetchMLP
    model = model_cls(D, E, mlp_dim=256, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    weight = torch.tensor(POS_WEIGHT, device=device)
    # 与原训练脚本一致，独立头使用各距离的全部有效样本，仅 ms234 要求完整三步。
    obs, seq, dec = train.indices(steps[0], steps[-1])
    vo, vs, vd = val.indices(steps[0], steps[-1])
    validate = lr.evaluate_multistep_234 if multi else lr.evaluate_single_step
    best_loss = math.inf
    tag = f"L{source(target):02d}->L{target:02d} {name}"
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(obs), device=device)
        total = torch.zeros((), device=device)
        for ix in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            x = obs[ix]
            pred = model(train.h[x].float(), train.z[x].float())
            # seq 和 dec 指向本任务的第一个目标。独立头只取该步，ms234 再取后两步。
            b_seq, b_dec = seq[ix], dec[ix]
            loss = 0.0
            for j in range(len(steps)):
                y = lr.build_window_multihot(train.top, b_dec + j, 1, E)
                z = train.tz[b_seq + j].float()
                loss = loss + lr.single_step_loss(pred[:, j] if multi else pred, y, z, weight)
            if multi:
                loss = loss / 3.0
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        sched.step()
        metrics = validate(model, val.h, val.z, val.tz, val.top, vo, vs, vd,
                           K, weight, args.batch_size, 1.0)
        vl = metrics["val_loss"]
        if not math.isfinite(vl):
            raise FloatingPointError(f"{tag} epoch {epoch} 验证损失异常")
        if vl < best_loss:
            best_loss, best_epoch, best_metrics = vl, epoch, metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"{tag}  {epoch:02d}/{args.epochs}  train={total.item()/len(obs):.5f} "
              f"val={vl:.5f}  best={best_epoch}  "
              f"{'窗口' if multi else '单步'} P@1={metrics['p1']:.2%} "
              f"P@6={metrics['pk']:.2%} R@12={metrics['r2k']:.2%}", flush=True)

    row = dict(src_layer=source(target), tgt_layer=target, scheme=name, best_epoch=best_epoch,
               val_loss=best_loss, train_samples=len(obs), val_samples=len(vo),
               params=sum(p.numel() for p in model.parameters()))
    payload = dict(**row, model=MODEL, src_mode="hybrid", steps=steps, num_steps=len(steps),
                   hidden_size=D, num_experts=E, top_k=K, mlp_dim=256, dropout=0.2,
                   pos_weight=POS_WEIGHT, state_dict=best_state, metrics=best_metrics)
    if not multi:
        payload.update(d_min=steps[0], d_max=steps[0])
    with checkpoint(target, name).open("wb") as f:
        torch.save(payload, f)
    row["eval_target"] = "[t+2,t+4]" if multi else f"t+{steps[0]}"
    row["avg_active"] = best_metrics["avg_active"]
    for column, key in (("P@1", "p1"), ("P@2", "p2"), ("P@3", "p3"), ("P@6", "pk"),
                        ("R@6", "r1k"), ("R@12", "r2k"), ("R@18", "r3k")):
        row[column] = best_metrics[key]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs 和 batch-size 必须为正整数")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    paths = traces("train_pool")
    tr, va = lr.stratified_split(paths, lr.load_meta(DATA / "train_pool"), 0.2, SEED)
    if (len(tr), len(va)) != (1200, 300):
        raise ValueError(f"训练池不完整或划分异常，当前 train={len(tr)} val={len(va)}")
    for name in SCHEMES:
        checkpoint(1, name).parent.mkdir(parents=True, exist_ok=True)
    config = dict(model=MODEL, layers=LAYERS, src_mode="hybrid", schemes=SCHEMES,
                  seed=SEED, batch_size=args.batch_size, epochs=args.epochs,
                  lr=5e-4, weight_decay=1e-3, mlp_dim=256, dropout=0.2,
                  val_ratio=0.2, bce_weight=1.0, pos_weight=POS_WEIGHT,
                  loss="KL + weighted BCE; ms234 averages the three step losses",
                  train=[p.name for p in tr], val=[p.name for p in va])
    with (RUN / "run.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{device} | Train {len(tr)} | Val {len(va)} | 26 × 4 | {RUN}", flush=True)
    with (RUN / "val_best_longrange_full.csv").open("w", encoding="utf-8", newline="") as f:
        writer = None
        for target in LAYERS:
            print(f"[{target}/26] 加载激活", flush=True)
            train, val = LayerData(tr, target, device), LayerData(va, target, device)
            for name in SCHEMES:
                row = fit(name, target, train, val, args)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            del train, val

    print(f"已保存 104 个最佳权重和验证结果到 {RUN}。测试需手动执行 eval_longrange_full.py。", flush=True)


if __name__ == "__main__":
    main()
