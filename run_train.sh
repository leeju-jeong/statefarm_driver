#!/bin/bash

# State Farm Driver Detection 학습 스크립트

# 프로젝트 루트로 이동
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Python 경로 확인
if [ -f "/root/miniconda/envs/dl/bin/python" ]; then
    PYTHON="/root/miniconda/envs/dl/bin/python"
elif [ -f "/opt/anaconda3/envs/dl/bin/python" ]; then
    PYTHON="/opt/anaconda3/envs/dl/bin/python"
elif command -v python3 &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    echo "Error: Python not found!"
    exit 1
fi

echo "Using Python: ${PYTHON}"
echo "Run with nohup:"
echo "  nohup ${PYTHON} scripts/train.py > train.log 2>&1 &"
