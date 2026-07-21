"""第 5+6 课：训练循环 + 在 RTX 5060 上实际训练。

训练 GPT 的本质：给模型看 token 序列，让它预测下一个 token。
模型猜错了 → loss 大 → 反向传播 → 更新参数 → 下次猜更准。
"""

import os
import json
import time
import math
import torch
from model import GPT, GPTConfig
from tokenizer import CharTokenizer

# ── 超参数（全部集中在这里，方便调）──
class TrainConfig:
    # 数据
    batch_size = 32           # 每次喂多少条序列
    block_size = 256          # 每条序列多长
    max_iters = 2000          # 训练步数
    eval_interval = 200       # 每 N 步验证一次
    eval_iters = 50           # 验证时取多少 batch 平均

    # 优化器
    learning_rate = 3e-4      # 初始学习率
    min_lr = 1e-5             # 最小学习率（cosine 衰减到底）
    weight_decay = 0.1        # 权重衰减（只对 >=2 维的参数）
    beta1 = 0.9
    beta2 = 0.95
    grad_clip = 1.0           # 梯度裁剪——防止某个 batch 梯度过大

    # 学习率调度
    warmup_iters = 100        # 前 100 步线性预热

    # 系统
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "float16"         # RTX 5060 支持 fp16，省显存加速
    compile = False           # PyTorch 2.0 编译加速（可选）

    # 保存
    out_dir = "checkpoints"


# ── 数据加载 ──
def get_batch(data, batch_size, block_size, device):
    """从语料中随机切一段连续的 token 序列作为一个 batch。

    GPT 训练数据格式:
      输入: [t0, t1, t2, ..., t{n-1}]
      目标: [t1, t2, t3, ..., tn   ]  ← 每个位置往后移一位
    模型的任务就是"给定前面的 token，猜下一个是什么"。
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.tensor(data[i:i + block_size], dtype=torch.long) for i in ix])
    y = torch.stack([torch.tensor(data[i + 1:i + 1 + block_size], dtype=torch.long) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, eval_iters, batch_size, block_size, device):
    """在训练集和验证集上各跑 N 个 batch，取平均 loss。"""
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data[split], batch_size, block_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it, config):
    """学习率调度：warmup → cosine decay。"""
    # ① 线性预热
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    # ② 如果超过 max_iters，保持在 min_lr
    if it > config.max_iters:
        return config.min_lr
    # ③ Cosine 衰减
    decay_ratio = (it - config.warmup_iters) / (config.max_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


# ── 主函数 ──
def main():
    cfg = TrainConfig()
    os.makedirs(cfg.out_dir, exist_ok=True)

    # 关键信息
    print(f"  设备: {cfg.device}")
    print(f"  精度: {cfg.dtype}")
    print(f"  训练步数: {cfg.max_iters}")
    print(f"  batch_size: {cfg.batch_size} × block_size: {cfg.block_size}")
    print(f"  每步处理: {cfg.batch_size * cfg.block_size:,} tokens")
    print(f"  总计: {cfg.batch_size * cfg.block_size * cfg.max_iters:,} tokens\n")

    # ── 准备数据 ──
    print("加载语料 + 创建字符级tokenizer...")
    with open("corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    print(f"  词表大小: {tokenizer.vocab_size}")

    # 编码（字符级是一对一映射，瞬间完成）
    print(f"  编码语料 ({len(text):,} 字符)...")
    data = tokenizer.encode(text[:2_000_000])
    print(f"  Token 总数: {len(data):,}")
    tokenizer.save("tokenizer.json")

    # 90% 训练 / 10% 验证
    split = int(len(data) * 0.9)
    train_data = data[:split]
    val_data = data[split:]
    print(f"  训练: {len(train_data):,} tokens | 验证: {len(val_data):,} tokens\n")

    data_dict = {"train": train_data, "val": val_data}

    # ── 创建模型 ──
    print("创建模型...")
    model_config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg.block_size,
    )
    model = GPT(model_config)
    model.to(cfg.device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,} (~{total_params/1e6:.1f}M)")
    print(f"  模型大小: {total_params * 4 / 1024**2:.1f} MB (fp32)\n")

    # ── 优化器 ──
    # AdamW: 只对 >=2 维的参数做 weight_decay
    decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))

    # ── 训练循环 ──
    print(f"{'='*60}")
    print(f"  开始训练！预计 {cfg.max_iters} 步，~30~60 分钟")
    print(f"{'='*60}\n")

    t0 = time.time()
    tokens_processed = 0
    best_val_loss = float("inf")

    for step in range(1, cfg.max_iters + 1):
        # 学习率
        lr = get_lr(step, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 取数据
        X, Y = get_batch(train_data, cfg.batch_size, cfg.block_size, cfg.device)

        # 前向 + 反向
        _, loss = model(X, Y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optimizer.step()
        tokens_processed += cfg.batch_size * cfg.block_size

        # 验证 + 打印
        if step % cfg.eval_interval == 0 or step == 1:
            elapsed = time.time() - t0
            losses = estimate_loss(model, data_dict, cfg.eval_iters,
                                   cfg.batch_size, cfg.block_size, cfg.device)
            print(f"  [{step:5d}/{cfg.max_iters}] "
                  f"train_loss: {losses['train']:.4f} "
                  f"val_loss: {losses['val']:.4f} "
                  f"lr: {lr:.1e} "
                  f"tok/s: {tokens_processed / elapsed:.0f}")

            # 保存最好的模型
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save({
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "config": model_config,
                }, os.path.join(cfg.out_dir, "best_model.pt"))
                print(f"    → 保存最佳模型 (val_loss: {best_val_loss:.4f})")

    # ── 训练完成 ──
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  训练完成！")
    print(f"  耗时: {elapsed/60:.1f} 分钟")
    print(f"  总 token: {tokens_processed:,}")
    print(f"  最终 val_loss: {best_val_loss:.4f}")
    print(f"  模型保存在: {cfg.out_dir}/best_model.pt")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
