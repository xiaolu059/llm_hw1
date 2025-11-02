# src/dataset.py

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from src.tokenizer import SimpleTokenizer
from src.config import *


class WikiTextDataset(Dataset):
    """
    用于从本地加载的 WikiText-2 数据集的自定义 PyTorch Dataset 类。
    """

    def __init__(self, split, tokenizer):
        """
        参数:
            split (str): 'train', 'validation', 或 'test'.
            tokenizer: 训练好的分词器.
        """
        # --- 关键修改：从本地路径加载 ---
        # 如果你没有 pyarrow, 需要先 pip install pyarrow
        dataset = load_dataset(DATA_FILE_PATH, split=split)

        self.tokenizer = tokenizer
        self.max_len = MAX_SEQ_LENGTH

        # 过滤空行并将所有文本连接成一个长字符串
        text_list = [item['text'] for item in dataset if item['text'].strip() != '']

        # 将所有文本编码成一个巨大的 token ID 列表
        self.encoded_ids = []
        for text in text_list:
            self.encoded_ids.extend(self.tokenizer.encode(text))

    def __len__(self):
        """返回可以创建多少个不重叠的序列"""
        return (len(self.encoded_ids) - 1) // self.max_len

    def __getitem__(self, idx):
        """获取一个数据样本 (input, target)"""
        start_idx = idx * self.max_len
        end_idx = start_idx + self.max_len

        src = torch.tensor(self.encoded_ids[start_idx:end_idx], dtype=torch.long)
        tgt = torch.tensor(self.encoded_ids[start_idx + 1:end_idx + 1], dtype=torch.long)

        return src, tgt


def create_dataloaders(tokenizer):
    """创建训练和验证的 DataLoader"""
    train_dataset = WikiTextDataset(split="train", tokenizer=tokenizer)
    val_dataset = WikiTextDataset(split="validation", tokenizer=tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader


def get_tokenizer():
    """训练或加载一个词元分析器"""
    try:
        tokenizer = SimpleTokenizer.load(TOKENIZER_FILE)
        print(f"Tokenizer loaded from {TOKENIZER_FILE}")
    except Exception:
        print("Training a new tokenizer from local WikiText-2 dataset...")
        # 从本地数据集加载训练数据
        dataset = load_dataset(DATA_FILE_PATH, split="train")

        def get_training_corpus():
            batch_size = 1000
            for i in range(0, len(dataset), batch_size):
                # yield [item['text'] for item in dataset[i: i + batch_size]]
                yield dataset[i: i + batch_size]['text']

        tokenizer = SimpleTokenizer(get_training_corpus(), vocab_size=TOKENIZER_VOCAB_SIZE)
        tokenizer.save(TOKENIZER_FILE)
        print(f"Tokenizer trained and saved to {TOKENIZER_FILE}")

    return tokenizer
