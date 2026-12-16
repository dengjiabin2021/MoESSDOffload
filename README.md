# MoESSDOffload

面向资源受限端侧设备的混合专家（MoE）模型三级存储卸载、专家缓存与长短程两级预取实验仓库。

---

## 目录结构

```text
MoESSDOffload/
├── model/                                             # 模型目录（Git 仅追踪下载脚本，忽略权重文件）
│   └── download_models.sh                             # 按传入参数按需下载指定模型 (deepseek / qwen / all / 自定义ID)
│
├── dataset/                                           # 原始开源数据集目录（Git 仅追踪下载脚本）
│   └── download_datasets.sh                           # 下载 UltraChat、COIG-CQIA、GSM8K、CodeAlpaca、HumanEval、LongBench
│
├── data/                                              # 实验采集与生成的中间数据（Git 全部忽略）
│   ├── routing_traces/                                # [实验一产物] 1000 条原始路由轨迹
│   └── prefetch_activations/                          # [实验三产物] 预取神经网络数据目录
│       ├── prompts/                                   #   train_pool_prompts.jsonl (1500条) 与 test_prompts.jsonl (400条)
│       ├── DeepSeek-V2-Lite-Chat/                     #   router_weights.npz + train_pool/<id>.npz
│       └── Qwen1.5-MoE-A2.7B-Chat/                    #   router_weights.npz + train_pool/<id>.npz
│
├── experiment/                                        # 各阶段实验代码
│   ├── 01_routing_collection/                         # 实验一：原始路由轨迹提取
│   │   ├── prepare_prompts.py
│   │   └── collect_routing.py
│   ├── 02_cache_policy/                               # 实验二：长短期双指数衰减加权专家缓存策略
│   │   └── run_cache_policy.py
│   └── 03_prefetch_predictor/                         # 实验三：长短程预取轻量预测神经网络
│       └── data_collection/                           #   第一步：请求抽样 + 按所选模型采集激活向量
│           ├── prepare_prompts.py
│           └── collect_activations.py
│
├── result/                                            # 实验评测结果与图表
│   └── cache_policy/                                  # 实验二缓存策略对比实验最终图表与选参结果
│
├── .gitignore
├── .gitattributes
├── requirements.txt
└── README.md
```

---

## 实验运行指南

### 1. 按需下载模型与数据集（在 GPU 服务器上执行）

模型下载与激活采集均**通过参数显式选择模型**（不固定死，支持分阶段逐个模型开展实验）：

```bash
# 先只下载 DeepSeek 模型（后续需要时再执行 bash model/download_models.sh qwen）
bash model/download_models.sh deepseek

# 下载全部 6 个开源文本数据集
bash dataset/download_datasets.sh
```

> **环境提示**：`DeepSeek-V2-Lite-Chat` 需使用 `transformers==4.36.2`，`Qwen1.5-MoE-A2.7B-Chat` 需使用 `transformers==4.40.2`（详见 `requirements.txt`）。

### 2. 实验三：采集预取神经网络训练数据

```bash
# 第一步：抽样生成 1500 条训练池 (train_pool_prompts.jsonl) 与 400 条独立测试集 (test_prompts.jsonl)
python experiment/03_prefetch_predictor/data_collection/prepare_prompts.py --model deepseek

# 第二步（冒烟测试）：通过 --model 选择 deepseek，单卡跑前 2 条确认正常
CUDA_VISIBLE_DEVICES=0 python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
  --model deepseek --limit 2

# 第三步（正式采集 DeepSeek）：多卡并发采集 1500 条训练池激活数据（支持断点续跑）
python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
  --model deepseek --multi-gpu --gpus 8 --num-shards 16

# 后续做 Qwen 时，先下载 qwen 模型并切换环境，再把 --model 改为 qwen 即可：
# bash model/download_models.sh qwen
# python experiment/03_prefetch_predictor/data_collection/collect_activations.py \
#   --model qwen --multi-gpu --gpus 8 --num-shards 16
```

采集输出自动按所选模型存放于 `data/prefetch_activations/<模型目录名>/`：
- `router_weights.npz`：各 MoE 层真实的门控线性层权重矩阵 `[L, E, D]`（约 6 MB）；
- `train_pool/<id>.npz`：每条请求的 Router 前激活向量 `hidden_states [L, P_tail + T, D]`（`P_tail <= 8`）、全专家打分 `router_logits [L, P_tail + T, E]` 以及完整的 Prefill/Decode 专家选择结果。

### 3. 实验二：复现专家缓存策略对比实验

```bash
python experiment/02_cache_policy/run_cache_policy.py --benchmark
```
