# train.py

import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt

from torch.optim.lr_scheduler import LambdaLR

# 从 src 模块导入必要的类和配置
from src.model import TransformerEncoder
from src.dataset import get_tokenizer, create_dataloaders
from src.config import *


class LanguageModel(nn.Module):
    """
    一个包装了 Transformer Encoder 的语言模型。
    它在 Encoder 的基础上增加了一个线性层，用于预测下一个词。
    """

    def __init__(self, vocab_size):
        super().__init__()
        # 初始化 Transformer Encoder
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=EMBEDDING_DIM,
            num_layers=NUM_LAYERS,
            num_heads=NUM_HEADS,
            d_ff=FEED_FORWARD_DIM,
            max_seq_length=MAX_SEQ_LENGTH,
            dropout=DROPOUT_RATE
        )
        # 输出层，将 Transformer 的输出映射回词汇表大小
        self.out = nn.Linear(EMBEDDING_DIM, vocab_size)

    def forward(self, src, src_mask):
        """
        前向传播。
        """
        # 通过 Encoder
        enc_output = self.encoder(src, src_mask)
        # 通过输出层得到 logits
        output = self.out(enc_output)
        return output


def create_padding_mask(seq, pad_token_id):
    """
    为输入序列创建填充掩码 (padding mask)。
    掩码的作用是在注意力计算中忽略填充位。
    """
    # seq 形状: [batch_size, seq_len]
    # mask 形状: [batch_size, 1, 1, seq_len]
    mask = (seq != pad_token_id).unsqueeze(1).unsqueeze(2)
    return mask


def train_epoch(model, dataloader, optimizer, criterion, device, scheduler=None):
    """
    执行一个训练 epoch。
    """
    model.train()  # 设置模型为训练模式
    total_loss = 0

    # 使用 tqdm 显示进度条
    progress_bar = tqdm(dataloader, desc="Training")
    for src, tgt in progress_bar:
        # 将数据移动到指定设备
        src = src.to(device)
        tgt = tgt.to(device)

        # 创建填充掩码
        src_mask = create_padding_mask(src, dataloader.dataset.tokenizer.pad_token_id).to(device)

        # --- 前向传播 ---
        optimizer.zero_grad()  # 清空梯度
        output = model(src, src_mask)

        # --- 计算损失 ---
        # output 形状: [batch_size, seq_len, vocab_size]
        # tgt 形状: [batch_size, seq_len]
        # view(-1, ...) 将张量展平，以便计算交叉熵损失
        loss = criterion(output.view(-1, output.size(-1)), tgt.view(-1))

        # --- 反向传播 ---
        loss.backward()

        # --- 梯度裁剪 ---
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_VAL)

        optimizer.step()

        # --- 新增：更新学习率 ---
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        # 显示当前学习率
        current_lr = scheduler.get_last_lr()[0] if scheduler else LEARNING_RATE
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{current_lr:.6f}"})

    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """
    在验证集上评估模型。
    """
    model.eval()  # 设置模型为评估模式
    total_loss = 0

    with torch.no_grad():  # 在评估期间不计算梯度
        progress_bar = tqdm(dataloader, desc="Evaluating")
        for src, tgt in progress_bar:
            src = src.to(device)
            tgt = tgt.to(device)

            src_mask = create_padding_mask(src, dataloader.dataset.tokenizer.pad_token_id).to(device)

            output = model(src, src_mask)

            loss = criterion(output.view(-1, output.size(-1)), tgt.view(-1))
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / len(dataloader)

# --- 定义一个简单的学习率调度器 ---
def get_simple_scheduler(optimizer, num_training_steps):
    """
    一个简单的线性预热 (warmup) 和衰减 (decay) 调度器
    """
    # 预热步数，例如总步数的 10%
    num_warmup_steps = int(0.1 * num_training_steps)

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            # 线性预热阶段
            return float(current_step) / float(max(1, num_warmup_steps))
        # 线性衰减阶段
        return max(
            0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps))
        )

    return LambdaLR(optimizer, lr_lambda)


def main():
    """
    主函数：初始化所有组件并开始训练。
    """
    # 1. 设置设备
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. 获取/训练词元分析器
    tokenizer = get_tokenizer()
    vocab_size = tokenizer.get_vocab_size()

    # 3. 创建 DataLoader
    train_loader, val_loader = create_dataloaders(tokenizer)

    # 4. 初始化模型、损失函数和优化器
    model = LanguageModel(vocab_size).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)  # 忽略填充位的损失
    # ---使用 AdamW 优化器 ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # 初始化调度器 ---
    scheduler = None
    if USE_SCHEDULER:
        num_training_steps = len(train_loader) * NUM_EPOCHS
        scheduler = get_simple_scheduler(optimizer, num_training_steps)

    # 5. 训练循环
    train_losses = []
    val_losses = []

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,scheduler)
        val_loss = evaluate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch + 1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # 6. 保存模型
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    # 7. 绘制并保存训练曲线
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss Curves")
    plt.savefig("results/loss_curve.png")
    print("Loss curve saved to results/loss_curve.png")


if __name__ == "__main__":
    # 确保 results 目录存在
    import os

    if not os.path.exists('results'):
        os.makedirs('results')
    # 设置环境变量以避免 OMP 错误 (可选)
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    main()