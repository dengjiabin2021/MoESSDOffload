"""步骤 2：运行 DeepSeek-V2-Lite 或 Qwen1.5-MoE 推理，记录每条请求在 Prefill 与 Decode 阶段每层、每词元的专家激活轨迹（生成 `data/` 下的 `.npz` 与 `meta_shard*.jsonl`）。

支持两种方式：
1. 单卡运行（或冒烟测试）：
   CUDA_VISIBLE_DEVICES=0 python experiment/01_routing_collection/collect_routing.py \
     --model model/DeepSeek-V2-Lite-Chat --prompts prompts.jsonl --temperature greedy --limit 2 --out traces_smoke

2. 多卡并发分片采集（自动在多张 GPU 上分片运行并展示总进度条，支持断点续跑）：
   python experiment/01_routing_collection/collect_routing.py \
     --multi-gpu --gpus 8 --num-shards 16 \
     --model model/DeepSeek-V2-Lite-Chat --prompts prompts.jsonl \
     --temperatures greedy recommended 1 --out-root data/routing_traces/DeepSeek-V2-Lite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def prompt_seed(base_seed: int, prompt_id: str) -> int:
    """按请求 ID 固定随机种子，确保结果与分片数量、执行顺序无关。"""
    return int.from_bytes(hashlib.sha256(f"{base_seed}-{prompt_id}".encode()).digest()[:4], "little")


def make_generation_config(model_dir: str, temperature: str, max_new_tokens: int, pad_token_id: int):
    from transformers import GenerationConfig

    cfg = GenerationConfig.from_pretrained(model_dir)
    if temperature == "greedy":
        defaults = GenerationConfig()
        cfg.do_sample = False
        cfg.temperature = defaults.temperature
        cfg.top_p = defaults.top_p
        cfg.top_k = defaults.top_k
    elif temperature == "recommended":
        if not cfg.temperature or cfg.temperature <= 0:
            raise SystemExit(f"{model_dir}/generation_config.json 未配置正数 temperature")
        cfg.do_sample = True
    else:
        value = float(temperature)
        if value <= 0:
            raise SystemExit("--temperature 数值必须为正数")
        cfg.do_sample, cfg.temperature, cfg.top_p, cfg.top_k = True, value, 1.0, 0
    cfg.max_new_tokens = max_new_tokens
    cfg.pad_token_id = cfg.pad_token_id if cfg.pad_token_id is not None else pad_token_id
    return cfg


class RoutingRecorder:
    """挂载前向 Hook，捕获每层 MoE Router 选中的 Top-k 专家编号与门控权重。"""

    def __init__(self, model):
        import torch

        self._torch = torch
        self.model_type = model.config.model_type
        if self.model_type == "qwen2_moe":
            self.num_experts = int(model.config.num_experts)
        elif hasattr(model.config, "n_routed_experts"):
            self.num_experts = int(model.config.n_routed_experts)
        else:
            raise RuntimeError(f"不支持的 MoE 模型类型: {self.model_type}")
        self.top_k = int(model.config.num_experts_per_tok)
        self.layers = []

        for name, module in model.named_modules():
            if type(module).__name__ == "MoEGate":
                layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
                self.layers.append(layer)
                module.register_forward_hook(self._make_deepseek_hook(layer))
            elif self.model_type == "qwen2_moe" and type(module).__name__ == "Qwen2MoeSparseMoeBlock":
                layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
                self.layers.append(layer)
                module.register_forward_hook(self._make_qwen_hook(layer))

        self.layers.sort()
        if not self.layers:
            raise RuntimeError("未找到 MoE 路由模块，请检查模型结构与 transformers 版本")
        self.reset()

    def _make_qwen_hook(self, layer: int):
        torch = self._torch

        def hook(module, inputs, output):
            logits = output[1].detach()
            weight = torch.softmax(logits, dim=1, dtype=torch.float32)
            weight, idx = torch.topk(weight, module.top_k, dim=-1)
            if module.norm_topk_prob:
                weight = weight / weight.sum(dim=-1, keepdim=True)
            weight = weight.to(inputs[0].dtype)
            self._record(layer, idx, weight)

        return hook

    def _make_deepseek_hook(self, layer: int):
        def hook(_module, _inputs, output):
            self._record(layer, output[0].detach(), output[1].detach())

        return hook

    def _record(self, layer: int, idx, weight):
        torch = self._torch
        if idx.ndim != 2 or idx.shape != weight.shape or idx.shape[-1] != self.top_k:
            raise RuntimeError(f"layer {layer}: 路由输出维度异常 {idx.shape}, {weight.shape}")
        order = torch.argsort(weight, dim=-1, descending=True)
        self.calls[layer].append((
            torch.gather(idx, -1, order).to("cpu", torch.int16),
            torch.gather(weight, -1, order).to("cpu", torch.float32),
        ))

    def reset(self):
        self.calls = {layer: [] for layer in self.layers}

    def collect(self, prompt_len: int):
        import numpy as np
        torch = self._torch

        out = {k: [] for k in ("prefill_topk_idx", "prefill_topk_weight", "decode_topk_idx", "decode_topk_weight")}
        for layer in self.layers:
            calls = self.calls[layer]
            if not calls or calls[0][0].shape[0] != prompt_len:
                raise RuntimeError(f"layer {layer}: prefill 记录行数与 prompt_len={prompt_len} 不一致")
            if any(c[0].shape[0] != 1 for c in calls[1:]):
                raise RuntimeError(f"layer {layer}: decode 单步调用行数不为 1")
            k = calls[0][0].shape[1]
            for j, suffix in ((0, "topk_idx"), (1, "topk_weight")):
                out[f"prefill_{suffix}"].append(calls[0][j].numpy())
                rest = [c[j] for c in calls[1:]]
                out[f"decode_{suffix}"].append(torch.cat(rest).numpy() if rest else np.zeros((0, k)))

        arrays = {key: np.stack(v) for key, v in out.items()}
        for ph in ("prefill", "decode"):
            arrays[f"{ph}_topk_idx"] = arrays[f"{ph}_topk_idx"].astype(np.int16)
            arrays[f"{ph}_topk_weight"] = arrays[f"{ph}_topk_weight"].astype(np.float32)
        return arrays


def run_single_worker(args) -> int:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(args.out, exist_ok=True)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    mine = [p for i, p in enumerate(prompts) if i % args.num_shards == args.shard_id]
    if args.limit:
        mine = mine[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    gen_cfg = make_generation_config(args.model, args.temperature, args.max_new_tokens, tok.eos_token_id)
    sampling = {
        "temperature_setting": args.temperature,
        "do_sample": bool(gen_cfg.do_sample),
        "temperature": gen_cfg.temperature,
        "top_p": gen_cfg.top_p,
        "top_k": gen_cfg.top_k,
    }

    rec = RoutingRecorder(model)
    meta_path = os.path.join(args.out, f"meta_shard{args.shard_id:02d}.jsonl")
    print(f"shard {args.shard_id}: {len(mine)} prompts, MoE layers {rec.layers[0]}..{rec.layers[-1]}", flush=True)

    for n, item in enumerate(mine, start=1):
        npz_path = os.path.join(args.out, f"{item['id']}.npz")
        if os.path.exists(npz_path):
            continue
        input_ids = tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda:0")
        attention_mask = torch.ones_like(input_ids)
        prompt_len = input_ids.shape[1]

        seed = prompt_seed(args.seed, item["id"])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        rec.reset()
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_cfg,
                use_cache=True,
            )
        elapsed = time.time() - t0

        new_tokens = out[0, prompt_len:]
        arrays = rec.collect(prompt_len)
        arrays["input_ids"] = input_ids[0].cpu().numpy().astype(np.int32)
        arrays["output_ids"] = new_tokens.cpu().numpy().astype(np.int32)
        arrays["layers"] = np.array(rec.layers)
        decode_steps = arrays["decode_topk_idx"].shape[1]
        assert decode_steps == max(len(new_tokens) - 1, 0)

        tmp_path = npz_path + ".tmp.npz"
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, npz_path)

        meta = {
            "id": item["id"],
            "category": item["category"],
            "source": item["source"],
            "prompt_len": prompt_len,
            "gen_len": int(new_tokens.shape[0]),
            "decode_steps": decode_steps,
            "model": args.model,
            "model_type": rec.model_type,
            "num_experts": rec.num_experts,
            "experts_top_k": rec.top_k,
            **sampling,
            "seed": seed if gen_cfg.do_sample else None,
            "ended_with_eos": bool(new_tokens.numel() and new_tokens[-1].item() == tok.eos_token_id),
            "seconds": round(elapsed, 2),
            "output_head": tok.decode(new_tokens[:64], skip_special_tokens=True),
        }
        with open(meta_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(mine)}] {item['id']} P={prompt_len} T={decode_steps} {elapsed:.1f}s", flush=True)
    return 0


def _detect_gpu_count() -> int:
    res = subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit("未检测到 nvidia-smi，请通过 --gpus 显式指定 GPU 数量")
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        raise SystemExit("未检测到可用 GPU")
    return len(lines)


def _progress_line(label: str, completed: int, total: int, elapsed: float) -> str:
    frac = completed / total if total else 1.0
    filled = int(30 * frac)
    return f"{label} [{'#' * filled}{'-' * (30 - filled)}] {completed}/{total} ({frac:.1%}) elapsed={int(elapsed)}s"


def run_multi_gpu_orchestrator(args) -> int:
    gpu_count = args.gpus if args.gpus > 0 else _detect_gpu_count()
    with open(args.prompts, encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise SystemExit("prompts 文件为空或包含重复 id")

    temps = list(args.temperatures)
    gen_cfg_file = Path(args.model) / "generation_config.json"
    if "recommended" in temps and "1" in temps and gen_cfg_file.is_file():
        rec_temp = json.loads(gen_cfg_file.read_text(encoding="utf-8")).get("temperature")
        if rec_temp is not None and float(rec_temp) == 1.0:
            print("模型 recommended 温度即为 1.0，自动跳过重复的 temperature=1 采集")
            temps = [t for t in temps if t != "1"]

    out_root = Path(args.out_root or (Path("data") / "routing_traces" / Path(args.model).name))
    tty = sys.stdout.isatty()

    for temp in temps:
        label = temp if temp in ("greedy", "recommended") else f"temp{temp.replace('.', '_')}"
        out_dir = out_root / label
        out_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        last_print = -float("inf")

        def show(force=False):
            nonlocal last_print
            now = time.monotonic()
            done = sum((out_dir / f"{rid}.npz").is_file() for rid in ids)
            if force or now - last_print >= (2 if tty else 30):
                line = _progress_line(label, done, len(ids), now - started)
                print(("\r" + line + "\033[K") if tty else line, end="" if tty else "\n", flush=True)
                last_print = now
            return done

        show(force=True)
        for base in range(0, args.num_shards, gpu_count):
            workers = []
            try:
                for gpu, shard in enumerate(range(base, min(base + gpu_count, args.num_shards))):
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                    cmd = [
                        sys.executable, "-u", str(Path(__file__).resolve()),
                        "--model", args.model,
                        "--prompts", args.prompts,
                        "--out", str(out_dir),
                        "--num-shards", str(args.num_shards),
                        "--shard-id", str(shard),
                        "--max-new-tokens", str(args.max_new_tokens),
                        "--temperature", temp,
                        "--seed", str(args.seed),
                    ]
                    workers.append((shard, subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
                while True:
                    show()
                    codes = [p.poll() for _, p in workers]
                    for (shard, proc), code in zip(workers, codes):
                        if code is not None and code != 0:
                            err = proc.stderr.read() if proc.stderr else ""
                            raise RuntimeError(f"分片 {shard} 异常退出 (code={code}):\n{err}")
                    if all(c is not None for c in codes):
                        break
                    time.sleep(1)
            finally:
                for _, proc in workers:
                    if proc.poll() is None:
                        proc.terminate()
        done = show(force=True)
        if tty:
            print()
        if done != len(ids):
            raise RuntimeError(f"{label} 未完整采集: {done}/{len(ids)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model/DeepSeek-V2-Lite-Chat", help="本地模型目录")
    ap.add_argument("--prompts", default="prompts.jsonl", help="输入请求 JSONL 路径")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--out", default="traces", help="单温度输出目录")
    ap.add_argument("--temperature", default="greedy", help="单次运行温度: greedy | recommended | 正数")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="仅运行前 N 条")

    ap.add_argument("--multi-gpu", action="store_true", help="启用多 GPU 自动分片调度模式")
    ap.add_argument("--gpus", type=int, default=0, help="并发 GPU 数（0 表示自动检测）")
    ap.add_argument("--temperatures", nargs="+", default=["greedy", "recommended", "1"])
    ap.add_argument("--out-root", default="", help="多温度输出根目录（默认 data/routing_traces/<模型名>）")
    args = ap.parse_args()

    if args.multi_gpu:
        sys.exit(run_multi_gpu_orchestrator(args))
    else:
        sys.exit(run_single_worker(args))


if __name__ == "__main__":
    main()
