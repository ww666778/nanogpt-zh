"""nanoGPT 核心模型：多头注意力 + Transformer Block + 完整 GPT。

从第 2 课的单头注意力进化而来。这是项目的中心文件，
第 5~7 课都会 import 它。
"""

import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════
# ① 多头因果自注意力
# ══════════════════════════════════════════

class CausalSelfAttention(nn.Module):
    """
    多头注意力 = 多个"单头注意力"并行，每个头关注不同的模式。
    比如一个头关注语法，另一个关注实体关系。
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "嵌入维度必须能被头数整除"

        # 把 Q、K、V 三个矩阵合并成一个大矩阵（效率更高）
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # 输出投影——把拼接的多头结果映射回原始维度
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head

        # Causal mask（和 2 课一样）
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
        )

    def forward(self, x):
        B, T, C = x.shape

        # 一次性算 Q、K、V（3 * n_embd 的输出分三份）
        qkv = self.c_attn(x)                        # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)     # 各 (B, T, C)

        # 拆成多头：(B, T, C) → (B, n_head, T, head_size)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        # 注意力（每个头独立做，但用同一个 batch 矩阵乘法并行）
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_size))
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        y = attn @ v                               # (B, n_head, T, head_size)

        # 拼回头：(B, n_head, T, head_size) → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 输出投影
        return self.c_proj(y)


# ══════════════════════════════════════════
# ② 前馈网络（MLP）
# ══════════════════════════════════════════

class MLP(nn.Module):
    """
    每个 Transformer 层的"思考"部分。
    Attention 负责"查什么"，MLP 负责"想什么"。
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)   # 升维
        self.gelu   = nn.GELU()                                                   # 非线性
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)    # 降维

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


# ══════════════════════════════════════════
# ③ Transformer Block
# ══════════════════════════════════════════

class Block(nn.Module):
    """
    一层 Transformer = Attention + MLP，外加 LayerNorm 和残差连接。
    GPT-2 的做法：LayerNorm 放在子层之前（Pre-LN）。
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp  = MLP(config)

    def forward(self, x):
        # 残差连接: x = x + fn(LayerNorm(x))
        x = x + self.attn(self.ln_1(x))   # 注意力：查什么
        x = x + self.mlp(self.ln_2(x))    # MLP：怎么想
        return x


# ══════════════════════════════════════════
# ④ 完整 GPT 模型
# ══════════════════════════════════════════

@dataclass
class GPTConfig:
    """模型超参数——集中管理，一条命令改全部。"""
    vocab_size: int  = 6000
    block_size: int  = 256     # 最大上下文长度
    n_embd: int      = 384     # 嵌入维度
    n_head: int      = 6       # 注意力头数
    n_layer: int     = 6       # Transformer 层数
    dropout: float   = 0.1     # 训练时随机丢弃神经元比例


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Token 嵌入 + 位置嵌入
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),   # word token embedding
            wpe = nn.Embedding(config.block_size,  config.n_embd),  # word position embedding
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),                     # 最后的 LayerNorm
        ))

        # LM Head：把 384 维向量映射回 6000 维（每个词的分数）
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 权重共享：token embedding 和 lm_head 用同一套权重
        # 这是 GPT-2 的技巧——省参数 + 效果更好
        self.transformer.wte.weight = self.lm_head.weight

        # 初始化权重（GPT-2 的做法）
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        idx:     (B, T) token ID 序列
        targets: (B, T) 目标 token ID（训练时给，推理时不给）

        返回: logits (B, T, vocab_size) + loss（如果给了 targets）
        """
        B, T = idx.shape
        assert T <= self.config.block_size, f"序列长度 {T} 超过 block_size {self.config.block_size}"

        # Token 嵌入 + 位置嵌入
        tok_emb = self.transformer.wte(idx)                          # (B, T, C)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.transformer.wpe(pos)                          # (T, C)

        x = self.transformer.drop(tok_emb + pos_emb)                 # (B, T, C)

        # 过所有 Transformer 层
        for block in self.transformer.h:
            x = block(x)

        # 最后的 LayerNorm + LM Head
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)                                     # (B, T, vocab_size)

        # 计算 loss
        loss = None
        if targets is not None:
            # 把 (B, T, V) 和 (B, T) 展平成 (B*T, V) 和 (B*T)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # (B*T, vocab_size)
                targets.view(-1),                   # (B*T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        自回归生成——每次生成一个 token，拼到序列后面，再喂进去生成下一个。
        temperature=1.0 无修改，<1.0 更确定，>1.0 更随机。
        top_k 只从概率最高的 k 个中采样。
        """
        for _ in range(max_new_tokens):
            # 如果序列太长，只取最后 block_size 个 token
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # 只取最后一个位置的 logits

            # Top-K 采样（可选）
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # 按概率采样
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ══════════════════════════════════════════
# ⑤ 自测：前向传播 + 生成
# ══════════════════════════════════════════

if __name__ == "__main__":
    config = GPTConfig()
    model = GPT(config)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  GPT 模型配置:")
    print(f"    词表: {config.vocab_size} | 上下文: {config.block_size}")
    print(f"    嵌入: {config.n_embd} | 头数: {config.n_head} | 层数: {config.n_layer}")
    print(f"    总参数: {total_params:,} (~{total_params/1e6:.1f}M)")
    print(f"    可训练: {trainable:,}")

    # 前向传播测试
    B, T = 2, 64
    idx = torch.randint(0, config.vocab_size, (B, T))
    logits, loss = model(idx, targets=idx)  # targets=idx 只是为了测试
    print(f"\n  前向传播: idx {idx.shape} → logits {logits.shape}")
    print(f"  Loss (随机输入): {loss.item():.4f} (≈ ln(6000)={math.log(config.vocab_size):.1f})")
    print(f"  理论初始 loss = ln(词表大小)，因为随机权重均匀猜每个词")

    # 生成测试
    start = torch.randint(0, config.vocab_size, (1, 5))
    generated = model.generate(start, max_new_tokens=20, temperature=1.0)
    print(f"\n  随机生成: 输入 {start[0].tolist()}")
    print(f"              输出 {generated[0].tolist()}")
    print(f"  (现在生成的是随机 token，训练后才会像中文)")

    # 显存估算
    mem = total_params * 4 / 1024**2  # fp32: 每参数 4 字节
    print(f"\n  模型大小 (fp32): {mem:.1f} MB")
    print(f"  (训练时 ×4: 模型 + 梯度 + 优化器 ×2 ≈ {mem*4:.0f} MB)")
