"""第 2 课：单头自注意力 + 位置编码——Transformer 的心脏。

公式: Attention(Q,K,V) = softmax(Q·K^T / √d_k + mask) · V

每一步都有注释——这是你面试手推的参考代码。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════
# ① 单头自注意力（Self-Attention）
# ══════════════════════════════════════════

class SingleHeadAttention(nn.Module):
    """
    输入:  x     (B, T, C)  — B=batch, T=序列长度, C=嵌入维度
    输出:  out   (B, T, C)  — 每个位置都"关注"了所有之前的位置

    流程:
    1. x 通过三个线性层变成 Q, K, V
    2. Q·K^T 算出"每个位置对其他位置的关注度"
    3. 除以 √d_k 防止点积太大导致 softmax 饱和
    4. 加上 causal mask（只看过去，不看未来）
    5. softmax → 关注权重
    6. 用权重对 V 加权求和 → 输出
    """

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.head_size = head_size

        # 三个线性层：Q, K, V（各自把一个 C 维向量映射到 head_size 维）
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Causal mask：一个下三角矩阵——位置 i 只能看到位置 ≤ i
        # 这不是参数，不会被训练，用 register_buffer 存
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        B, T, C = x.shape  # batch, 序列长度, 嵌入维度

        # 第 1 步：计算 Q, K, V
        q = self.query(x)  # (B, T, head_size)
        k = self.key(x)    # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # 第 2 步：计算注意力分数矩阵
        # q @ k.T → (B, T, head_size) @ (B, head_size, T) → (B, T, T)
        # 矩阵中 [i, j] 表示 "位置 i 对位置 j 的关注度"
        attn = (q @ k.transpose(-2, -1))  # (B, T, T)

        # 第 3 步：缩放——防止点积值太大导致 softmax 梯度消失
        attn = attn / (self.head_size ** 0.5)  # √d_k

        # 第 4 步：causal mask——把"未来"位置设为 -∞
        # softmax(-∞) = 0，所以模型无法关注未来
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

        # 第 5 步：softmax——把分数变成概率分布
        attn = F.softmax(attn, dim=-1)

        # 第 6 步：加权求和 V
        out = attn @ v  # (B, T, T) @ (B, T, head_size) → (B, T, head_size)
        return out


# ══════════════════════════════════════════
# ② 位置编码（Positional Encoding）
# ══════════════════════════════════════════

class LearnedPositionalEncoding(nn.Module):
    """
    Attention 本身不知道"顺序"——给它 [A, B] 和 [B, A] 是完全一样的输入。
    位置编码就是给每个位置一个唯一的"身份标签"，让模型知道谁在前谁在后。

    这里用的是"学习式"位置编码（GPT 的做法）：
    每个位置有一个可训练的向量，训练中自动学会距离概念。
    """
    def __init__(self, n_embd, block_size):
        super().__init__()
        # (1, block_size, n_embd)：位置 0 到 255 各有一个 384 维向量
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))

    def forward(self, x):
        # x 是 (B, T, C)，只取前 T 个位置的编码加上去
        return x + self.pos_emb[:, :x.shape[1], :]


# ══════════════════════════════════════════
# ③ 一个小实验——可视化 Attention
# ══════════════════════════════════════════

if __name__ == "__main__":
    B, T, C = 2, 8, 64       # batch=2, 序列=8, 嵌入=64
    head_size = 64
    block_size = 256

    x = torch.randn(B, T, C)

    attn_layer = SingleHeadAttention(C, head_size, block_size)
    pos_enc = LearnedPositionalEncoding(C, block_size)

    # 位置编码
    x = pos_enc(x)

    # 注意力
    out = attn_layer(x)

    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {out.shape}")
    print(f"  Q/K/V 权重参数: query={tuple(attn_layer.query.weight.shape)}, "
          f"key={tuple(attn_layer.key.weight.shape)}, value={tuple(attn_layer.value.weight.shape)}")
    print(f"  Causal mask: {block_size}x{block_size} 下三角矩阵")
    print(f"  参数量: {sum(p.numel() for p in attn_layer.parameters()):,}")
    print(f"  位置编码参数量: {sum(p.numel() for p in pos_enc.parameters()):,}")

    # 看看 causal mask 长什么样（8x8 版本）
    print(f"\n  Causal Mask (8x8):")
    print(f"  0 = 不能看, 1 = 能看")
    mask_8 = attn_layer.mask[0, 0, :8, :8].int()
    for i in range(8):
        row = " ".join(str(mask_8[i, j].item()) for j in range(8))
        print(f"    位置{i}: [{row}]")
    print(f"\n  位置 i 只能看到位置 ≤ i 的 token")
    print(f"  这就是 GPT '自回归'的数学实现——预测下一个词时不能偷看答案")
