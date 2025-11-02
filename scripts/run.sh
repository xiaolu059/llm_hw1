#!/bin/bash

# 设置随机种子以保证可复现性
# 注意：PyTorch 的可复现性还需要在 Python 代码中设置种子
# 这里仅为示例，完整的可复现性设置应在 train.py 中完成。
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SEED=42

echo "Running Transformer training script..."

# 使用 python 执行训练脚本
# --config 参数是作业中的一个示例，我们这里直接从 src/config.py 读取配置
# 如果要实现更灵活的配置，可以使用 argparse 解析 YAML 文件
python train.py

echo "Training finished."