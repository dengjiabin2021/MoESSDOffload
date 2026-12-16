#!/usr/bin/env bash
# 使用 ModelScope 下载全部实验所需的开源数据集到当前 dataset/ 目录。
#
# 包含四大类共 6 个数据集：
#   1. chat (英文)   : swift/ultrachat_200k        -> dataset/ultrachat_200k
#   2. chat (中文)   : m-a-p/COIG-CQIA             -> dataset/coig_cqia
#   3. math          : AI-ModelScope/gsm8k         -> dataset/gsm8k
#   4. code (训练池) : AI-ModelScope/CodeAlpaca-20k -> dataset/codealpaca_20k
#   5. code (测试集) : opencompass/humaneval       -> dataset/humaneval
#   6. longdoc(中英) : ZhipuAI/LongBench           -> dataset/LongBench
#
# 用法（在项目根目录或 dataset/ 目录下均可执行）：
#   bash dataset/download_datasets.sh              # 下载全部数据集
#   bash dataset/download_datasets.sh coig         # 仅下载指定数据集 (ultrachat|coig|gsm8k|codealpaca|humaneval|longbench)
set -euo pipefail

TARGET=${1:-all}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIP_INDEX=${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
LONGBENCH_MIRROR=${LONGBENCH_MIRROR:-https://hf-mirror.com/datasets/THUDM/LongBench/resolve/main/data.zip}

if ! command -v modelscope >/dev/null 2>&1; then
  echo "Installing modelscope CLI..."
  pip install -U modelscope -i "$PIP_INDEX"
fi

download_ultrachat() {
  echo "== [Chat-EN] UltraChat-200k"
  modelscope download --dataset swift/ultrachat_200k --local_dir "$SCRIPT_DIR/ultrachat_200k"
}

download_coig() {
  echo "== [Chat-ZH] COIG-CQIA"
  modelscope download --dataset m-a-p/COIG-CQIA --local_dir "$SCRIPT_DIR/coig_cqia" \
    || modelscope download --dataset AI-ModelScope/COIG-CQIA --local_dir "$SCRIPT_DIR/coig_cqia"
}

download_gsm8k() {
  echo "== [Math] GSM8K"
  modelscope download --dataset AI-ModelScope/gsm8k --local_dir "$SCRIPT_DIR/gsm8k"
}

download_codealpaca() {
  echo "== [Code-Train] CodeAlpaca-20k"
  modelscope download --dataset AI-ModelScope/CodeAlpaca-20k --local_dir "$SCRIPT_DIR/codealpaca_20k"
}

download_humaneval() {
  echo "== [Code-Test] HumanEval"
  modelscope download --dataset opencompass/humaneval --local_dir "$SCRIPT_DIR/humaneval"
}

download_longbench() {
  echo "== [LongDoc-EN/ZH] LongBench"
  local lb_dir="$SCRIPT_DIR/LongBench"
  mkdir -p "$lb_dir"
  modelscope download --dataset ZhipuAI/LongBench --local_dir "$lb_dir" \
    || echo "ModelScope LongBench failed, falling back to mirror..."

  local zip_file
  zip_file=$(find "$lb_dir" -name 'data.zip' | head -n 1 || true)
  if [ -z "$zip_file" ] && [ -z "$(find "$lb_dir" -name 'qasper.jsonl' 2>/dev/null | head -n 1)" ]; then
    echo "Downloading LongBench data.zip from $LONGBENCH_MIRROR"
    zip_file="$lb_dir/data.zip"
    wget -c -O "$zip_file" "$LONGBENCH_MIRROR"
  fi
  if [ -n "$zip_file" ]; then
    unzip -o -q "$zip_file" -d "$lb_dir"
  fi

  for subset in qasper multifieldqa_en gov_report multi_news multifieldqa_zh dureader vcsum; do
    local f
    f=$(find "$lb_dir" -name "${subset}.jsonl" | head -n 1 || true)
    if [ -z "$f" ]; then
      echo "ERROR: missing LongBench subset ${subset}.jsonl under $lb_dir" >&2
      exit 1
    fi
    echo "  verified: $f ($(wc -l < "$f") lines)"
  done
}

case "$TARGET" in
  all)
    download_ultrachat
    download_coig
    download_gsm8k
    download_codealpaca
    download_humaneval
    download_longbench
    ;;
  ultrachat)  download_ultrachat ;;
  coig)       download_coig ;;
  gsm8k)      download_gsm8k ;;
  codealpaca) download_codealpaca ;;
  humaneval)  download_humaneval ;;
  longbench)  download_longbench ;;
  *)
    echo "Unknown target '$TARGET'. Usage: bash dataset/download_datasets.sh [all|ultrachat|coig|gsm8k|codealpaca|humaneval|longbench]" >&2
    exit 1
    ;;
esac

echo "== Dataset download completed under $SCRIPT_DIR"
