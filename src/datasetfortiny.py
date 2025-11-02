import torch
from torch.utils.data import Dataset, DataLoader
from src.tokenizer import SimpleTokenizer
from src.config import TOKENIZER_FILE, MAX_SEQ_LENGTH, BATCH_SIZE, DATA_FILE_PATH, TOKENIZER_VOCAB_SIZE


class LocalTextDataset(Dataset):
    """
    用于本地文本文件 (如 Tiny Shakespeare) 的自定义 PyTorch Dataset 类。
    """

    def __init__(self, split, tokenizer, encoded_text):
        """
        初始化。

        参数:
            split (str): 数据集划分 ('train' 或 'validation')。
            tokenizer: 已经训练好的词元分析器。
            encoded_text (list): 包含整个文本的 token ID 列表。
        """
        self.tokenizer = tokenizer
        self.max_len = MAX_SEQ_LENGTH

        # 将整个文本数据分割成训练集和验证集 (90% 训练, 10% 验证)
        n = len(encoded_text)
        if split == 'train':
            self.encoded_text = encoded_text[:int(n * 0.9)]
        else:  # 'validation'
            self.encoded_text = encoded_text[int(n * 0.9):]

    def __len__(self):
        """返回数据集的长度，即可以创建多少个不重叠的序列"""
        # 减去1是因为目标序列需要向后移动一位
        return (len(self.encoded_text) - 1) // self.max_len

    def __getitem__(self, idx):
        """
        获取一个数据样本。
        """
        start_idx = idx * self.max_len
        end_idx = start_idx + self.max_len

        # 确保不会越界
        if end_idx + 1 > len(self.encoded_text):
            # 如果是最后一个 batch，可能会短一点，这里我们简单地截断
            end_idx = len(self.encoded_text) - 2

        # 输入序列
        src = torch.tensor(self.encoded_text[start_idx:end_idx], dtype=torch.long)
        # 目标序列 (输入序列向左平移一位)
        tgt = torch.tensor(self.encoded_text[start_idx + 1:end_idx + 1], dtype=torch.long)

        # 如果序列长度不足 max_len，进行填充 (padding)
        pad_id = self.tokenizer.pad_token_id
        src_padded = torch.full((self.max_len,), pad_id, dtype=torch.long)
        tgt_padded = torch.full((self.max_len,), pad_id, dtype=torch.long)

        src_padded[:len(src)] = src
        tgt_padded[:len(tgt)] = tgt

        return src_padded, tgt_padded


def create_dataloaders(tokenizer):
    """
    创建训练和验证的 DataLoader。
    """
    # 1. 读取本地文件
    with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
        text = f.read()

    # 2. 将整个文本编码成 token ID
    full_encoded_text = tokenizer.encode(text)

    # 3. 创建 Dataset 实例
    train_dataset = LocalTextDataset(split="train", tokenizer=tokenizer, encoded_text=full_encoded_text)
    val_dataset = LocalTextDataset(split="validation", tokenizer=tokenizer, encoded_text=full_encoded_text)

    # 4. 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader


def get_tokenizer():
    """
    从本地文件训练或加载一个词元分析器。
    """
    try:
        # 尝试加载已经训练好的词元分析器
        tokenizer = SimpleTokenizer.load(TOKENIZER_FILE)
        print(f"Tokenizer loaded from {TOKENIZER_FILE}")
    except Exception:
        # 如果加载失败，则从本地文件重新训练
        print("Training a new tokenizer from local file...")

        # 定义一个迭代器，用于从本地文件读取文本进行训练
        def get_training_corpus():
            with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
                for line in f:
                    yield line.strip()

        tokenizer = SimpleTokenizer(get_training_corpus(), vocab_size=TOKENIZER_VOCAB_SIZE)
        tokenizer.save(TOKENIZER_FILE)
        print(f"Tokenizer trained and saved to {TOKENIZER_FILE}")

    return tokenizer