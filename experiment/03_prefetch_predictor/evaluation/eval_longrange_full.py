"""手动评估 DeepSeek 全 26 层长程预测头。默认测试集，可指定 --split val。

使用旧版各任务的全部有效样本（可用 prefill 尾部观测）。
各层内按样本汇总 P，按真实活跃专家数汇总 R。全层结果为 26 层等权平均。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train_longrange_full as full
import train_longrange_schemes as lr

K, E = full.K, full.E
NAMES = ("d1", "w2_4", *full.SCHEMES)
PREC_KS = (1, 2, 3, K)
RECALL_KS = (K, 2 * K, 3 * K)
METRICS = ["avg_active", *(f"P@{b}" for b in PREC_KS), *(f"R@{b}" for b in RECALL_KS)]


def weight_path(target, name):
    if name in ("d1", "w2_4"):
        folder = lr.RESULT_ROOT / full.MODEL / "checkpoints_hybrid"
        return folder / f"mlp_L{full.source(target):02d}_to_L{target:02d}_{name}.pt"
    return full.checkpoint(target, name)


def load_models(target, device):
    nets = {}
    for name in NAMES:
        path = weight_path(target, name)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        expected = dict(src_layer=full.source(target), tgt_layer=target, hidden_size=full.D,
                        num_experts=E, top_k=K)
        if name in full.SCHEMES:
            expected.update(scheme=name, steps=full.SCHEMES[name], pos_weight=full.POS_WEIGHT)
        else:
            d_min, d_max = (1, 1) if name == "d1" else (2, 4)
            expected.update(d_min=d_min, d_max=d_max)
        if any(ck.get(key) != val for key, val in expected.items()):
            raise ValueError(f"权重与目标不符 {path}")
        cls = lr.MultiStepPrefetchMLP if name == "ms234" else lr.SingleStepPrefetchMLP
        net = cls(full.D, E, mlp_dim=ck["mlp_dim"], dropout=ck.get("dropout", 0.2))
        net.load_state_dict(ck["state_dict"])
        nets[name] = net.to(device).eval()
    return nets


def comparisons(pred):
    yield 1, 1, {"d1": pred["d1"]}
    for j, d in enumerate((2, 3, 4)):
        name = f"d{d}"
        yield d, d, {name: pred[name], "ms234": pred["ms234"][:, j]}

    window = {"w2_4": pred["w2_4"]}
    independent = torch.stack([pred[f"d{d}"] for d in (2, 3, 4)], dim=1)
    for name, logits in (("d2+d3+d4", independent), ("ms234", pred["ms234"])):
        # 仅用作排序分数。KL+BCE 训练后不能把该分数视作已校准的并集概率。
        corrected = logits - math.log(full.POS_WEIGHT)
        window[f"{name}_softplus_sum"] = F.softplus(corrected).sum(dim=1)
        window[f"{name}_max"] = corrected.amax(dim=1)
    yield 2, 4, window


def sample_groups(data, obs):
    # obs 是请求拼接后的激活下标，包含 prefill 尾部。
    starts = np.asarray(data.spans)[:, 0]
    ix = obs.cpu().numpy()
    request = np.searchsorted(starts, ix, side="right") - 1
    cats = np.asarray(data.categories)[request]
    yield "ALL", np.ones(len(ix), dtype=bool)
    for category in np.unique(cats):
        yield category, cats == category


@torch.inference_mode()
def evaluate_layer(target, paths, meta, batch_size, device):
    nets = load_models(target, device)
    data = full.LayerData(paths, target, device, meta)
    # 同一个 t 的网络输出在单步、并集评估中复用。
    pred = {}
    for name, net in nets.items():
        pred[name] = torch.cat([
            net(h.float(), z.float())
            for h, z in zip(data.h.split(batch_size), data.z.split(batch_size))
        ])
    rows = []
    for first, last, scores in comparisons(pred):
        obs, _, dec = data.indices(first, last)
        truth = lr.build_window_multihot(data.top, dec, last - first + 1, E)
        active = truth.sum(dim=1).cpu().numpy().astype(np.int64)
        task = f"t+{first}" if first == last else "[t+2,t+4]"
        if first == last and not np.all(active == K):
            raise ValueError(f"L{target:02d} {task} 的真实 Top-{K} 有重复专家")
        groups = list(sample_groups(data, obs))
        for method, score in scores.items():
            top = score[obs].topk(3 * K, dim=-1).indices
            hits = truth.gather(1, top).to(torch.int32).cpu().numpy()
            for category, mask in groups:
                n = int(mask.sum())
                positives = int(active[mask].sum())
                cumulative = hits[mask].sum(axis=0, dtype=np.int64).cumsum()
                row = dict(src_layer=full.source(target), tgt_layer=target,
                           category=category, task=task, method=method, n_samples=n,
                           avg_active=positives / n)
                for b in PREC_KS:
                    row[f"P@{b}"] = float(cumulative[b - 1]) / (n * b)
                for b in RECALL_KS:
                    row[f"R@{b}"] = float(cumulative[b - 1]) / positives
                rows.append(row)
    return rows


def layer_means(rows):
    groups = defaultdict(list)
    keys = ("category", "task", "method")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    means = []
    for key, values in groups.items():
        if [r["tgt_layer"] for r in values] != full.LAYERS or len({r["n_samples"] for r in values}) != 1:
            raise ValueError(f"跨层样本或层数不一致 {key}")
        avg = dict(zip(keys, key), n_layers=len(values), n_samples_per_layer=values[0]["n_samples"])
        avg.update({m: sum(r[m] for r in values) / len(values) for m in METRICS})
        means.append(avg)
    return means


def report(out, split, rows):
    means = layer_means(rows)
    for level, records in (("per_layer", rows), ("mean26", means)):
        for task, window in (("single_d1_d4", False), ("window_2_4", True)):
            path = out / f"{split}_{task}_{level}_longrange_full.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(r for r in records if (r["task"] == "[t+2,t+4]") == window)
    print(f"\n{split} | 26 层平均")
    print("目标       方法                         样本数     P@1     P@2     P@3     P@6     R@6    R@12    R@18")
    for r in means:
        if r["category"] == "ALL":
            metrics = " ".join(f"{r[m]:7.2%}" for m in METRICS[1:])
            print(f"{r['task']:<10} {r['method']:<26} {r['n_samples_per_layer']:>7} {metrics}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test_set", "val"), default="test_set")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size 必须为正整数")
    config = json.loads((full.RUN / "run.json").read_text(encoding="utf-8"))
    if config["layers"] != full.LAYERS or config["model"] != full.MODEL or config["schemes"] != full.SCHEMES:
        raise ValueError("训练配置与全层长程评估不匹配")
    for target in full.LAYERS:
        for name in NAMES:
            path = weight_path(target, name)
            if not path.is_file():
                raise FileNotFoundError(path)
    if args.split == "val":
        paths = [full.DATA / "train_pool" / name for name in config["val"]]
        if (len(set(paths)) != 300 or set(config["train"]) & set(config["val"])
                or not all(p.is_file() for p in paths)):
            raise ValueError("验证集不完整或存在训练与验证请求重叠")
    else:
        paths = full.traces("test_set")
        if len(paths) != 400:
            raise ValueError("完整测试集应包含 400 条请求")
    out = full.RUN / "evaluation"
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = lr.load_meta(paths[0].parent)
    rows = []
    for target in full.LAYERS:
        print(f"[{args.split}] {target}/26 | {len(paths)} 条请求", flush=True)
        rows.extend(evaluate_layer(target, paths, meta, args.batch_size, device))
    report(out, args.split, rows)
    print(f"\n完整评估结果已保存到 {out}")


if __name__ == "__main__":
    main()
