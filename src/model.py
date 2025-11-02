# src/model.py

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    位置编码模块。
    它向输入嵌入中添加了关于序列中 token 相对或绝对位置的信息。
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        """
        初始化位置编码层。

        参数:
            d_model (int): 嵌入的维度 (模型的维度)。
            max_len (int): 支持的最大序列长度。
        """
        super().__init__()
        # 创建一个足够长的位置编码矩阵
        pe = torch.zeros(max_len, d_model)

        # 创建一个表示位置的张量，形状为 [max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # 计算除数项，用于 sin 和 cos 函数的频率
        # div_term 的形状为 [d_model/2]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 使用 sin 函数计算偶数索引的位置编码
        pe[:, 0::2] = torch.sin(position * div_term)

        # 使用 cos 函数计算奇数索引的位置编码
        pe[:, 1::2] = torch.cos(position * div_term)

        # 增加一个 batch 维度，使其能够与输入数据广播相加
        # pe 的形状变为 [1, max_len, d_model]
        pe = pe.unsqueeze(0)

        # 将 pe 注册为 buffer。buffer 是模型的一部分，但不是模型的参数，不会在反向传播中更新
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数:
            x (torch.Tensor): 输入的嵌入张量，形状为 [batch_size, seq_len, d_model]。

        返回:
            torch.Tensor: 添加了位置编码的嵌入张量。
        """
        # 将位置编码加到输入 x 上
        # self.pe[:, :x.size(1)] 会切片出与输入序列长度相匹配的位置编码
        x = x + self.pe[:, :x.size(1)]
        return x


class MultiHeadAttention(nn.Module):
    """
    多头注意力模块。
    """

    def __init__(self, d_model: int, num_heads: int):
        """
        初始化多头注意力层。

        参数:
            d_model (int): 模型的维度。
            num_heads (int): 注意力头的数量。
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # 定义 Q, K, V 和输出的线性变换层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        计算缩放点积注意力。
        """
        # 1. 计算 Q 和 K^T 的点积，得到注意力分数
        # Q, K, V 形状: [batch_size, num_heads, seq_len, d_k]
        # K.transpose(-2, -1) 形状: [batch_size, num_heads, d_k, seq_len]
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 2. 应用掩码 (如果提供)
        if mask is not None:
            # mask 的形状通常是 [batch_size, 1, 1, seq_len] 或 [batch_size, 1, seq_len, seq_len]
            # masked_fill_ 会将 mask 中值为 1 的位置用一个极小值填充，这样在 softmax 后会趋近于0
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        # 3. 对注意力分数应用 softmax，得到注意力权重
        attn_probs = torch.softmax(attn_scores, dim=-1)

        # 4. 将权重与 V 相乘
        output = torch.matmul(attn_probs, V)
        return output

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将输入张量 x 分割成多个头。
        输入 x 形状: [batch_size, seq_len, d_model]
        输出形状: [batch_size, num_heads, seq_len, d_k]
        """
        batch_size, seq_length, d_model = x.size()
        return x.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将多个头的输出合并。
        输入 x 形状: [batch_size, num_heads, seq_len, d_k]
        输出形状: [batch_size, seq_len, d_model]
        """
        batch_size, num_heads, seq_length, d_k = x.size()
        # contiguous() 确保张量在内存中是连续的，这是调用 view 前的必要操作
        return x.transpose(1, 2).contiguous().view(batch_size, seq_length, self.d_model)

    def forward(self, Q, K, V, mask=None):
        """
        前向传播。
        """
        # 1. 对 Q, K, V 进行线性变换
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        # 2. 计算缩放点积注意力
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)

        # 3. 合并多头输出并进行最终的线性变换
        output = self.W_o(self.combine_heads(attn_output))
        return output


class PositionWiseFeedForward(nn.Module):
    """
    位置前馈网络 (FFN)。
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        初始化 FFN。

        参数:
            d_model (int): 模型的维度。
            d_ff (int): FFN 隐藏层的维度。
            dropout (float): Dropout 比率。
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        """
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class EncoderLayer(nn.Module):
    """
    Transformer 的单个 Encoder 层。
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        """
        初始化 Encoder 层。
        """
        super().__init__()
        # 多头自注意力层
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        # 前馈网络
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        # 两组 Layer Normalization 和 Dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        """
        # 1. 自注意力子层
        attn_output = self.self_attn(x, x, x, mask)
        # 残差连接和层归一化
        x = self.norm1(x + self.dropout1(attn_output))

        # 2. 前馈网络子层
        ff_output = self.feed_forward(x)
        # 残差连接和层归一化
        x = self.norm2(x + self.dropout2(ff_output))

        return x


class TransformerEncoder(nn.Module):
    """
    完整的 Transformer Encoder 模型。
    """

    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, max_seq_length: int,
                 dropout: float):
        """
        初始化 Transformer Encoder。
        """
        super().__init__()
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length)
        # 堆叠的 Encoder 层
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        前向传播。
        """
        # 1. 获取词嵌入和位置编码
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.dropout(x)

        # 2. 依次通过每个 Encoder 层
        for layer in self.layers:
            x = layer(x, mask)

        return x