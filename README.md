# nanoGPT-zh —— 从零手写 GPT，在 RTX 5060 上训练中文语言模型

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-red)](https://pytorch.org)

**不用 HuggingFace、不调 transformers 库。每一行 Transformer、每一行注意力、每一行训练循环都是手写的。** 在 RTX 5060 笔记本上用中文四大名著训练一个 13M 参数的小 GPT，5.6 分钟完成 2000 步训练。

## 快速开始

```bash
pip install torch numpy requests tqdm

# 下载语料（四大名著 + AI 文档）
python lesson0_corpus.py

# 训练
python train.py

# 生成
python generate.py
```

## 生成示例

训练后的模型能生成红楼风格的文本——即使过拟合了，模式学习是成功的：

**Prompt**: `黛玉道：`
**生成**: "我那里才見一樣了，若如今一場气又比一不住，我這樣，也不肯說．我們是這樣，你竟是得的好．"寶玉笑道："我听見他作人。"

角色名（寶玉、襲人、紫鵑）、对话结构（"笑道"、"道："）、句式节奏——模型从未被告知"这是红楼梦"，它自己从数据中发现的。

**Prompt**: `人工智能是`
**生成**: 模型把"人工智能"当成一个角色名，用红楼风格续写——因为语料中小说占 90%，模型学到的主流风格是古典小说。这是数据偏差的绝佳案例。

## 训练结果

| 指标 | 值 |
|---|---|
| 模型参数 | 13.0M |
| 词表大小 | 5,950（字符级） |
| 训练数据 | 1.85M 字符（四大名著 + AI 文档） |
| 训练时长 | 5.6 分钟（RTX 5060） |
| 最终 train_loss | 3.53（初始 8.73 → -60%） |
| 最佳 val_loss | 7.31（过拟合——数据量不足） |

**过拟合分析**：13M 参数 / 1.8M token = 参数是数据的 7 倍。GPT 的经验法则是数据 ≥ 参数的 10 倍。4M 参数的小模型或 20M+ token 的语料能让 val_loss 降到 5 以下。

## 架构

```
中文语料 → 字符级Tokenizer → token IDs
    → TokenEmbedding(5950, 384) + PositionEmbedding(256, 384)
    → 6× TransformerBlock(
        CausalSelfAttention(6 head × 64 dim)
        + LayerNorm + MLP(384 → 1536 → 384, GELU)
      )
    → LayerNorm → LM Head(384 → 5950) → logits → CrossEntropy → loss
```

## 手写模块清单

| 文件 | 内容 | 手写的核心代码 |
|---|---|---|
| `model.py` | GPT 完整模型 | 多头因果注意力、Transformer Block、残差+LayerNorm |
| `tokenizer.py` | 字符级分词器 | encode/decode、词表构建 |
| `train.py` | 训练循环 | DataLoader、AdamW、warmup+cosine decay、梯度裁剪 |
| `generate.py` | 文本生成 | 自回归采样、temperature、top-k |
| `lesson1_bpe.py` | BPE Tokenizer | 字节对编码全流程（训练/编码/解码） |
| `lesson2_attention.py` | 单头注意力 | Q·K^T/√d_k + causal mask 可视化 |

每一个模块都可以在面试时从零推到公式。

## 与之前项目的关联

本项目是 [Mini-Agent](https://github.com/ww666778/mini-agent)、[RAG](https://github.com/ww666778/rag-system)、[LoRA](https://github.com/ww666778/lora-finetune) 之后的第四个独立项目。

四个项目的技能层级递进：
- **Mini-Agent**：用模型（API 调用 + Agent 架构）
- **RAG**：补模型（检索增强 + 评测）
- **LoRA**：改模型（微调 + 适配器）
- **nanoGPT**：造模型（从零实现 Transformer + 训练循环）

合在一起 = 大模型应用岗完整技能闭环。

## 学会的东西

1. **Transformer 不是黑箱**：Q/K/V 三个矩阵的物理含义、多头如何"分而治之"、残差连接为什么能训练更深
2. **训练循环的每个细节都有原因**：learning rate warmup 防梯度过大、梯度裁剪防单 batch 爆炸、cosine decay 让收敛更平稳
3. **过拟合的判断**：train_loss 和 val_loss 的差距是最好的调试信号——差距大 = 模型在背答案
4. **数据规模决定一切**：13M 模型需要 ~130M token 才算合理训练，1.8M 只是证明"代码能跑"的级别
