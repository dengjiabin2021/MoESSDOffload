#!/usr/bin/env bash
# 使用 ModelScope 按需下载指定的 MoE 模型权重到 model/ 目录。
#
# 用法（必须显式指定要下载的模型，不固定死）：
#   bash model/download_models.sh deepseek                     # 下载 DeepSeek-V2-Lite-Chat (~31 GB)
#   bash model/download_models.sh qwen                         # 下载 Qwen1.5-MoE-A2.7B-Chat (~29 GB)
#   bash model/download_models.sh all                          # 一次性下载上述两个模型
#   bash model/download_models.sh <ModelScope模型ID> [本地目录名] # 下载任意其他 ModelScope 模型
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "请指定要下载的模型参数！" >&2
  echo "用法:" >&2
  echo "  bash model/download_models.sh deepseek               # 下载 DeepSeek-V2-Lite-Chat" >&2
  echo "  bash model/download_models.sh qwen                   # 下载 Qwen1.5-MoE-A2.7B-Chat" >&2
  echo "  bash model/download_models.sh all                    # 下载全部两个模型" >&2
  echo "  bash model/download_models.sh <org/repo> [dir_name]  # 下载任意其他模型" >&2
  exit 1
fi

TARGET=$1
CUSTOM_DIR=${2:-}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIP_INDEX=${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}

if ! command -v modelscope >/dev/null 2>&1; then
  echo "Installing modelscope CLI..."
  pip install -U modelscope -i "$PIP_INDEX"
fi

download_one() {
  local model_id="$1"
  local local_name="$2"
  local dst="$SCRIPT_DIR/$local_name"
  echo "== Downloading $model_id -> $dst"
  modelscope download --model "$model_id" --local_dir "$dst"
  ls -lh "$dst/config.json"
}

case "$TARGET" in
  deepseek|DeepSeek-V2-Lite-Chat)
    download_one "deepseek-ai/DeepSeek-V2-Lite-Chat" "DeepSeek-V2-Lite-Chat"
    ;;
  qwen|Qwen1.5-MoE-A2.7B-Chat)
    download_one "Qwen/Qwen1.5-MoE-A2.7B-Chat" "Qwen1.5-MoE-A2.7B-Chat"
    ;;
  all)
    download_one "deepseek-ai/DeepSeek-V2-Lite-Chat" "DeepSeek-V2-Lite-Chat"
    download_one "Qwen/Qwen1.5-MoE-A2.7B-Chat" "Qwen1.5-MoE-A2.7B-Chat"
    ;;
  */*)
    local_dir_name="${CUSTOM_DIR:-$(basename "$TARGET")}"
    download_one "$TARGET" "$local_dir_name"
    ;;
  *)
    echo "未知的模型简称 '$TARGET'。可选简称: deepseek | qwen | all，或传入完整的 ModelScope 模型 ID (如 org/model_name)。" >&2
    exit 1
    ;;
esac

echo "== 模型下载完成: $SCRIPT_DIR"
