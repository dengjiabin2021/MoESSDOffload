"""实验三（数据采集步骤 2）：对 `train_pool_prompts.jsonl`（1,500 条请求）执行 Greedy 解码，采集每层 Router 前激活向量与完整路由分数。

保存位置（默认写入 `data/prefetch_activations/<模型目录名>/`）：
1. `router_weights.npz`（每个模型仅导出 1 份，约 6 MB）：
   保存所有 MoE 层真实 Router 的门控线性层权重矩阵 `gate_weights [L, E, D]` 与归一化配置，方便后续完全脱离 30GB 原模型离线复现与初始化预测器。
2. `train_pool/<id>.npz`（每条请求 1 个文件，支持原子写入与断点续跑）：
   - `hidden_states`       : `float16 [L, P_tail + T, D]` —— 进入每层 Router 前的激活向量（仅保留 Prefill 最后 8 个词元 + 全部 T 个 Decode 词元）
   - `router_logits`       : `float16 [L, P_tail + T, E]` —— 对应的全部 E 个专家完整打分（64 维或 60 维，未截断）
   - `prefill_tail_len`    : `int32` 标量 (`P_tail = min(P, 8)`)，指明前多少行为 Prefill 尾部词元
   - `prefill_topk_idx`    : `int16 [L, P, k]`   —— 完整 Prefill 全程所有词元选中的 Top-k 专家编号（完整保留，供初始化缓存与统计基线使用）
   - `prefill_topk_weight` : `float16 [L, P, k]` —— 完整 Prefill 选中的专家门控混合权重
   - `decode_topk_idx`     : `int16 [L, T, k]`   —— Decode 全程所有步选中的 Top-k 专家编号
   - `decode_topk_weight`  : `float16 [L, T, k]` —— Decode 选中的专家门控混合权重
   - `input_ids`           : `int32 [P]`         —— 套用对话模板后的完整 Prompt token IDs
   - `output_ids`          : `int32 [T + 1]`     —— Greedy 生成的全部 token IDs
   - `layers`              : `int32 [L]`         —— 各 MoE 层在模型中的层号
3. `train_pool/meta_shard<分片号>.jsonl`：每条请求的长度、类别、语种、耗时等元数据。

用法（在项目根目录下执行；--model 必填，支持简称 deepseek / qwen，或任意本地模型目录路径）：
1. 单卡冒烟测试（跑前 2 条验证输出结构）：
   CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
     --model deepseek --limit 2

2. 多卡并发完整采集 1,500 条请求（自动分片并展示进度条，支持随时中断续跑）：
   python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
     --model deepseek --multi-gpu --gpus 8 --num-shards 16

   # 后续采集 Qwen（需先 bash model/download_models.sh qwen，并切换到 transformers==4.40.2 环境）：
   python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
     --model qwen --multi-gpu --gpus 8 --num-shards 16
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = PROJECT_ROOT / "model"
DEFAULT_PROMPTS = PROJECT_ROOT / "data" / "prefetch_activations" / "prompts" / "train_pool_prompts.jsonl"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "data" / "prefetch_activations"

MODEL_ALIASES = {
    "deepseek": ("DeepSeek-V2-Lite-Chat", "deepseek"),
    "deepseek-v2-lite": ("DeepSeek-V2-Lite-Chat", "deepseek"),
    "deepseek-v2-lite-chat": ("DeepSeek-V2-Lite-Chat", "deepseek"),
    "qwen": ("Qwen1.5-MoE-A2.7B-Chat", "qwen"),
    "qwen1.5-moe": ("Qwen1.5-MoE-A2.7B-Chat", "qwen"),
    "qwen1.5-moe-a2.7b-chat": ("Qwen1.5-MoE-A2.7B-Chat", "qwen"),
}


def resolve_model_dir(model_arg: str) -> Path:
    """将模型简称 (deepseek / qwen) 或显式路径解析为本地模型目录，并校验已下载。"""
    raw = model_arg.strip()
    alias = MODEL_ALIASES.get(raw.lower())
    if alias is not None:
        folder, dl_arg = alias
        resolved = (MODEL_ROOT / folder).resolve()
        if not (resolved / "config.json").is_file():
            raise SystemExit(
                f"未找到模型目录或 config.json: {resolved}\n"
                f"请先执行: bash model/download_models.sh {dl_arg}"
            )
        return resolved
    cand = Path(raw)
    if not cand.is_dir() and (MODEL_ROOT / raw).is_dir():
        cand = MODEL_ROOT / raw
    resolved = cand.resolve()
    if not (resolved / "config.json").is_file():
        raise SystemExit(f"未找到有效的模型目录 (缺少 config.json): {resolved}")
    return resolved


def make_greedy_config(model_dir: str, max_new_tokens: int, pad_token_id: int):
    from transformers import GenerationConfig

    cfg = GenerationConfig.from_pretrained(model_dir)
    defaults = GenerationConfig()
    cfg.do_sample = False
    cfg.temperature = defaults.temperature
    cfg.top_p = defaults.top_p
    cfg.top_k = defaults.top_k
    cfg.max_new_tokens = max_new_tokens
    cfg.pad_token_id = cfg.pad_token_id if cfg.pad_token_id is not None else pad_token_id
    return cfg


def _to_fp16_cpu(tensor, torch_mod):
    """安全裁剪至 float16 有限表示范围后拷贝至 CPU，避免极端激活值溢出为 inf。"""
    return tensor.detach().float().clamp(-65500.0, 65500.0).to(dtype=torch_mod.float16, device="cpu")


class ActivationAndRoutingRecorder:
    """捕获每层进入 Router 前的激活向量 (hidden_states)、全专家完整分数 (router_logits) 及最终选中的 Top-k 专家。"""

    def __init__(self, model, prefill_keep: int = 8):
        import torch
        import torch.nn.functional as F

        self._torch = torch
        self._F = F
        self.prefill_keep = int(prefill_keep)
        self.model_type = model.config.model_type
        self.hidden_size = int(model.config.hidden_size)
        self.top_k = int(model.config.num_experts_per_tok)
        self.norm_topk_prob = bool(getattr(model.config, "norm_topk_prob", False))
        self.routed_scaling_factor = float(getattr(model.config, "routed_scaling_factor", 1.0))

        if self.model_type == "qwen2_moe":
            self.num_experts = int(model.config.num_experts)
        elif hasattr(model.config, "n_routed_experts"):
            self.num_experts = int(model.config.n_routed_experts)
        else:
            raise RuntimeError(f"不支持的 MoE 模型类型: {self.model_type}")

        self.layers = []
        self._gate_modules = {}

        for name, module in model.named_modules():
            cls_name = type(module).__name__
            if cls_name == "MoEGate":
                layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
                self.layers.append(layer)
                self._gate_modules[layer] = module
                module.register_forward_hook(self._make_deepseek_hook(layer))
            elif self.model_type == "qwen2_moe" and cls_name == "Qwen2MoeSparseMoeBlock":
                layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
                self.layers.append(layer)
                self._gate_modules[layer] = module.gate
                module.register_forward_hook(self._make_qwen_hook(layer))

        self.layers.sort()
        if not self.layers:
            raise RuntimeError("未找到 MoE 路由模块，请检查模型结构与 transformers 版本")
        self.reset()

    def export_router_weights(self, save_path: Path) -> None:
        """导出各 MoE 层真实的 Router 门控矩阵 [L, E, D] 到单个 .npz 文件。"""
        import numpy as np
        torch = self._torch

        weights = []
        for layer in self.layers:
            gate = self._gate_modules[layer]
            w = gate.weight.detach().to(dtype=torch.float32, device="cpu").numpy()
            if w.shape != (self.num_experts, self.hidden_size):
                raise RuntimeError(f"layer {layer}: Router 权重形状异常 {w.shape}")
            weights.append(w)

        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = save_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_path,
            layers=np.array(self.layers, dtype=np.int32),
            gate_weights=np.stack(weights, axis=0),
            num_experts=np.int32(self.num_experts),
            top_k=np.int32(self.top_k),
            hidden_size=np.int32(self.hidden_size),
            norm_topk_prob=np.bool_(self.norm_topk_prob),
            routed_scaling_factor=np.float32(self.routed_scaling_factor),
        )
        os.replace(tmp_path, save_path)

    def _make_deepseek_hook(self, layer: int):
        torch, F = self._torch, self._F

        def hook(module, inputs, output):
            h_2d = inputs[0].detach().reshape(-1, self.hidden_size)
            logits = F.linear(h_2d.float(), module.weight.detach().float(), None)
            idx, weight = output[0].detach(), output[1].detach()
            self._record(layer, h_2d, logits, idx, weight)

        return hook

    def _make_qwen_hook(self, layer: int):
        torch = self._torch

        def hook(module, inputs, output):
            h_2d = inputs[0].detach().reshape(-1, self.hidden_size)
            logits = output[1].detach().reshape(-1, self.num_experts).float()
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            weight, idx = torch.topk(probs, module.top_k, dim=-1)
            if module.norm_topk_prob:
                weight = weight / weight.sum(dim=-1, keepdim=True)
            weight = weight.to(inputs[0].dtype)
            self._record(layer, h_2d, logits, idx, weight)

        return hook

    def _record(self, layer: int, h_2d, logits, idx, weight):
        torch = self._torch
        is_prefill_call = (len(self.topk_calls[layer]) == 0)

        # 完整保存每个词元的 Top-k 专家编号与混合权重（按权重降序排列）
        order = torch.argsort(weight, dim=-1, descending=True)
        sorted_idx = torch.gather(idx, -1, order).to(device="cpu", dtype=torch.int16)
        sorted_weight = _to_fp16_cpu(torch.gather(weight, -1, order), torch)
        self.topk_calls[layer].append((sorted_idx, sorted_weight))

        # 激活向量与全专家分数：Prefill 阶段当场在 GPU 上只截取最后 prefill_keep 个词元，极大节省内存
        if is_prefill_call:
            h_slice = h_2d[-self.prefill_keep :] if self.prefill_keep > 0 else h_2d[:0]
            l_slice = logits[-self.prefill_keep :] if self.prefill_keep > 0 else logits[:0]
        else:
            h_slice = h_2d
            l_slice = logits

        self.act_calls[layer].append((
            _to_fp16_cpu(h_slice, torch),
            _to_fp16_cpu(l_slice, torch),
        ))

    def reset(self):
        self.topk_calls = {layer: [] for layer in self.layers}
        self.act_calls = {layer: [] for layer in self.layers}

    def collect(self, prompt_len: int) -> dict:
        import numpy as np
        torch = self._torch

        expected_tail = min(prompt_len, self.prefill_keep)
        pre_idx_list, pre_w_list = [], []
        dec_idx_list, dec_w_list = [], []
        hidden_list, logits_list = [], []

        for layer in self.layers:
            t_calls = self.topk_calls[layer]
            a_calls = self.act_calls[layer]
            if not t_calls or t_calls[0][0].shape[0] != prompt_len:
                raise RuntimeError(f"layer {layer}: Prefill 捕获行数与 prompt_len={prompt_len} 不一致")
            if any(c[0].shape[0] != 1 for c in t_calls[1:]):
                raise RuntimeError(f"layer {layer}: Decode 单步捕获行数不为 1")
            if a_calls[0][0].shape[0] != expected_tail:
                raise RuntimeError(f"layer {layer}: Prefill 尾部激活长度 {a_calls[0][0].shape[0]} != {expected_tail}")

            pre_idx_list.append(t_calls[0][0].numpy())
            pre_w_list.append(t_calls[0][1].numpy())

            if len(t_calls) > 1:
                dec_idx_list.append(torch.cat([c[0] for c in t_calls[1:]], dim=0).numpy())
                dec_w_list.append(torch.cat([c[1] for c in t_calls[1:]], dim=0).numpy())
            else:
                dec_idx_list.append(np.zeros((0, self.top_k), dtype=np.int16))
                dec_w_list.append(np.zeros((0, self.top_k), dtype=np.float16))

            hidden_list.append(torch.cat([c[0] for c in a_calls], dim=0).numpy())
            logits_list.append(torch.cat([c[1] for c in a_calls], dim=0).numpy())

        return {
            "prefill_tail_len": np.int32(expected_tail),
            "hidden_states": np.stack(hidden_list, axis=0).astype(np.float16),
            "router_logits": np.stack(logits_list, axis=0).astype(np.float16),
            "prefill_topk_idx": np.stack(pre_idx_list, axis=0).astype(np.int16),
            "prefill_topk_weight": np.stack(pre_w_list, axis=0).astype(np.float16),
            "decode_topk_idx": np.stack(dec_idx_list, axis=0).astype(np.int16),
            "decode_topk_weight": np.stack(dec_w_list, axis=0).astype(np.float16),
            "layers": np.array(self.layers, dtype=np.int32),
        }


def run_single_worker(args) -> int:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = resolve_model_dir(args.model)
    model_root_out = Path(args.out).resolve() if args.out else (DEFAULT_OUT_ROOT / model_path.name)
    trace_out_dir = model_root_out / args.split
    trace_out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.prompts, encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    mine = [p for i, p in enumerate(prompts) if i % args.num_shards == args.shard_id]
    if args.limit > 0:
        mine = mine[: args.limit]

    tok = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    gen_cfg = make_greedy_config(str(model_path), args.max_new_tokens, tok.eos_token_id)

    rec = ActivationAndRoutingRecorder(model, prefill_keep=args.prefill_keep)
    router_weights_path = model_root_out / "router_weights.npz"
    if args.shard_id == 0 or not router_weights_path.is_file():
        rec.export_router_weights(router_weights_path)

    meta_path = trace_out_dir / f"meta_shard{args.shard_id:02d}.jsonl"
    save_fn = np.savez_compressed if args.compress else np.savez
    total = len(mine)
    done = sum((trace_out_dir / f"{item['id']}.npz").is_file() for item in mine)
    tty = sys.stdout.isatty()
    started = time.monotonic()
    run_done = 0
    label = f"{model_path.name}/greedy" if args.num_shards == 1 else f"{model_path.name}/shard{args.shard_id:02d}"

    print(
        f"[shard {args.shard_id:02d}] {total} prompts (已完成 {done}) | MoE layers {rec.layers[0]}..{rec.layers[-1]} "
        f"(L={len(rec.layers)}, E={rec.num_experts}, k={rec.top_k}, D={rec.hidden_size}, prefill_keep={args.prefill_keep})",
        flush=True,
    )

    def render_progress(last_info: str = "") -> None:
        elapsed = time.monotonic() - started
        eta_sec = (elapsed / run_done) * (total - done) if run_done > 0 else None
        line = _progress_line(label, done, total, elapsed, eta_sec=eta_sec, extra=last_info)
        if tty:
            print("\r" + line + "\033[K", end="", flush=True)
        else:
            print(line, flush=True)

    render_progress()

    for item in mine:
        npz_path = trace_out_dir / f"{item['id']}.npz"
        if npz_path.is_file():
            continue

        input_ids = tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda:0")
        attention_mask = torch.ones_like(input_ids)
        prompt_len = int(input_ids.shape[1])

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

        decode_steps = int(arrays["decode_topk_idx"].shape[1])
        prefill_tail_len = int(arrays["prefill_tail_len"])
        assert decode_steps == max(int(new_tokens.shape[0]) - 1, 0)
        assert arrays["hidden_states"].shape[1] == prefill_tail_len + decode_steps

        tmp_path = trace_out_dir / f"{item['id']}.npz.tmp.npz"
        save_fn(tmp_path, **arrays)
        os.replace(tmp_path, npz_path)

        meta = {
            "id": item["id"],
            "category": item["category"],
            "lang": item.get("lang", "unknown"),
            "source": item["source"],
            "prompt_len": prompt_len,
            "prefill_tail_len": prefill_tail_len,
            "gen_len": int(new_tokens.shape[0]),
            "decode_steps": decode_steps,
            "saved_seq_len": prefill_tail_len + decode_steps,
            "model": str(model_path.name),
            "model_type": rec.model_type,
            "num_experts": rec.num_experts,
            "experts_top_k": rec.top_k,
            "hidden_size": rec.hidden_size,
            "temperature_setting": "greedy",
            "ended_with_eos": bool(new_tokens.numel() and new_tokens[-1].item() == tok.eos_token_id),
            "seconds": round(elapsed, 2),
            "output_head": tok.decode(new_tokens[:64], skip_special_tokens=True),
        }
        with meta_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")

        done += 1
        run_done += 1
        render_progress(f"last={item['id']} ({elapsed:.1f}s)")

    if tty:
        print()
    return 0


def _detect_gpu_count() -> int:
    res = subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit("未检测到 nvidia-smi，请通过 --gpus 显式指定 GPU 数量")
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        raise SystemExit("未检测到可用 GPU")
    return len(lines)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _progress_line(
    label: str,
    completed: int,
    total: int,
    elapsed: float,
    eta_sec: float | None = None,
    extra: str = "",
) -> str:
    frac = completed / total if total else 1.0
    filled = int(30 * frac)
    eta_str = _format_duration(eta_sec) if eta_sec is not None else "--"
    suffix = f" | {extra}" if extra else ""
    return (
        f"{label} [{'#' * filled}{'-' * (30 - filled)}] "
        f"{completed}/{total} ({frac:.1%}) elapsed={_format_duration(elapsed)} eta={eta_str}{suffix}"
    )


def run_multi_gpu_orchestrator(args) -> int:
    if not Path(args.prompts).is_file():
        raise SystemExit(
            f"未找到请求文件: {args.prompts}\n"
            "请先执行: python experiment/03_prefetch_predictor/data_collection/prepare_prompts.py --model deepseek"
        )
    gpu_count = args.gpus if args.gpus > 0 else _detect_gpu_count()
    with open(args.prompts, encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise SystemExit("prompts 文件为空或包含重复 id")

    model_path = resolve_model_dir(args.model)
    model_root_out = Path(args.out).resolve() if args.out else (DEFAULT_OUT_ROOT / model_path.name)
    trace_out_dir = model_root_out / args.split
    trace_out_dir.mkdir(parents=True, exist_ok=True)

    tty = sys.stdout.isatty()
    started = time.monotonic()
    last_print = -float("inf")
    initial_done = sum((trace_out_dir / f"{rid}.npz").is_file() for rid in ids)
    label = f"{model_path.name}/greedy"

    def show(force: bool = False) -> int:
        nonlocal last_print
        now = time.monotonic()
        done = sum((trace_out_dir / f"{rid}.npz").is_file() for rid in ids)
        if force or now - last_print >= (2 if tty else 30):
            elapsed = now - started
            newly_done = done - initial_done
            eta_sec = (elapsed / newly_done) * (len(ids) - done) if newly_done > 0 else None
            line = _progress_line(label, done, len(ids), elapsed, eta_sec=eta_sec)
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
                    "--model", str(model_path),
                    "--split", str(args.split),
                    "--prompts", str(args.prompts),
                    "--out", str(model_root_out),
                    "--num-shards", str(args.num_shards),
                    "--shard-id", str(shard),
                    "--max-new-tokens", str(args.max_new_tokens),
                    "--prefill-keep", str(args.prefill_keep),
                ]
                if args.compress:
                    cmd.append("--compress")
                workers.append((
                    shard,
                    subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True),
                ))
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
        raise RuntimeError(f"未完整采集全部请求: {done}/{len(ids)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--model",
        required=True,
        help="必填：选择要采集的模型，支持简称 deepseek | qwen 或本地模型目录路径",
    )
    ap.add_argument(
        "--split",
        choices=["train_pool", "test_set"],
        default="train_pool",
        help="采集分组：train_pool（默认 1500 条训练池）或 test_set（400 条独立测试集）",
    )
    ap.add_argument("--prompts", default="", help="输入的 prompts jsonl 路径（留空则按 --split 自动选择）")
    ap.add_argument("--out", default="", help="输出目录（默认 data/prefetch_activations/<模型名>）")
    ap.add_argument("--prefill-keep", type=int, default=8, help="保留 Prefill 末尾多少个词元的激活向量 (默认 8)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--compress", action="store_true", help="使用 savez_compressed 压缩保存（默认不压缩以提高写盘吞吐）")

    # 单卡分片参数
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="仅采集当前分片前 N 条（冒烟测试）")

    # 多卡并发参数
    ap.add_argument("--multi-gpu", action="store_true", help="启用多 GPU 自动并发分片采集")
    ap.add_argument("--gpus", type=int, default=0, help="GPU 数量（0 表示通过 nvidia-smi 自动检测）")
    args = ap.parse_args()

    if not args.prompts:
        fname = "test_prompts.jsonl" if args.split == "test_set" else "train_pool_prompts.jsonl"
        args.prompts = str(DEFAULT_OUT_ROOT / "prompts" / fname)

    if args.multi_gpu and args.num_shards == 1:
        args.num_shards = 16

    if args.multi_gpu:
        sys.exit(run_multi_gpu_orchestrator(args))
    else:
        sys.exit(run_single_worker(args))


if __name__ == "__main__":
    main()
