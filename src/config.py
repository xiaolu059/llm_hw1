# src/config.py

# --- 数据集和词元分析器配置 ---
DATA_FILE_PATH = "data/wikitext"
TOKENIZER_VOCAB_SIZE = 20000       # 词汇表大小
TOKENIZER_FILE = "artifacts/tokenizer_wikitext.json" # 训练好的词元分析器保存路径

# --- 模型超参数 (与作业要求表3一致) ---
EMBEDDING_DIM = 256                # 嵌入维度 (d_model)
NUM_HEADS = 8                      # 注意力头的数量
FEED_FORWARD_DIM = 1024             # 前馈网络隐藏层维度
NUM_LAYERS = 4                     # Transformer Encoder 层数
DROPOUT_RATE = 0.1                 # Dropout 比率
MAX_SEQ_LENGTH = 256               # 输入序列最大长度

# --- 训练超参数 ---
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 30
OPTIMIZER_NAME = "AdamW"            # 优化器名称
DEVICE = "cuda"                    # 训练设备 "cuda" or "cpu"
MODEL_SAVE_PATH = "artifacts/model1.pth" # 模型保存路径

# --- 新增：调度器和梯度裁剪配置 ---
USE_SCHEDULER = True
GRADIENT_CLIP_VAL = 1.0            # 梯度裁剪阈值