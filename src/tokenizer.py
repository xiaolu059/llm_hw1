# src/tokenizer.py

from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path
import os


class SimpleTokenizer:
    def __init__(self, data_iterator, vocab_size=10000):
        """
        一个简单的 WordPiece 词元分析器。
        它会根据提供的数据迭代器训练一个新的词元分析器。

        参数:
            data_iterator: 用于训练的文本数据的迭代器 (例如，一个字符串列表)。
            vocab_size: 词汇表的大小。
        """
        # 初始化一个带有 WordPiece 模型的空词元分析器
        self.tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        # 使用空格进行预切分
        self.tokenizer.pre_tokenizer = Whitespace()

        # 定义训练器
        self.trainer = WordPieceTrainer(
            vocab_size=vocab_size,
            special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
        )

        # 训练词元分析器
        self.tokenizer.train_from_iterator(data_iterator, self.trainer)

        # 获取特殊 token 的 ID
        self.pad_token_id = self.tokenizer.token_to_id("[PAD]")

    def encode(self, text):
        """将文本编码为 ID 列表"""
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        """将 ID 列表解码为文本"""
        return self.tokenizer.decode(ids)

    def get_vocab_size(self):
        """获取词汇表大小"""
        return self.tokenizer.get_vocab_size()

    def save(self, path):
        """将词元分析器保存到文件"""
        # 确保存放的目录存在
        dir_path = os.path.dirname(path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        self.tokenizer.save(path)

    @classmethod
    def load(cls, path):
        """从文件加载词元分析器"""
        instance = cls.__new__(cls)  # 创建一个新实例但不调用 __init__
        instance.tokenizer = Tokenizer.from_file(path)
        instance.pad_token_id = instance.tokenizer.token_to_id("[PAD]")
        return instance