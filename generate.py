"""第 7 课：文本生成——让训练好的 nanoGPT "说话"。"""
import torch
from model import GPT, GPTConfig
from tokenizer import CharTokenizer

# ── 加载 ──
print("加载模型 + tokenizer...")
tokenizer = CharTokenizer.load("tokenizer.json")

checkpoint = torch.load("checkpoints/best_model.pt", map_location="cpu", weights_only=False)
config = checkpoint["config"]
model = GPT(config)
model.load_state_dict(checkpoint["model"])
model.eval()
model.to("cuda" if torch.cuda.is_available() else "cpu")
print(f"  val_loss: {checkpoint['val_loss']:.4f}, step: {checkpoint['step']}")
print(f"  参数: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# ── 生成函数 ──
@torch.no_grad()
def generate(prompt, max_tokens=100, temperature=0.8, top_k=50):
    """给一个开头，让模型续写。"""
    ids = tokenizer.encode(prompt)
    device = next(model.parameters()).device
    idx = torch.tensor([ids], dtype=torch.long).to(device)
    out = model.generate(idx, max_new_tokens=max_tokens,
                         temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


# ── 测试 ──
prompts = [
    "黛玉道：",
    "话说天下大势，",
    "人工智能是",
    "孙悟空笑道：",
    "却说那",
]

print(f"\n{'='*60}")
print(f"  nanoGPT 生成测试（temperature=0.8, top_k=50）")
print(f"{'='*60}")

for prompt in prompts:
    output = generate(prompt, max_tokens=80)
    print(f"\n  ┌─ prompt: {prompt}")
    print(f"  └─ 生成:  {output[len(prompt):]}")
    print(f"     (共 {len(output)} 字)")

# ── 不同温度对比 ──
print(f"\n{'='*60}")
print(f"  温度对比: 低温=确定 vs 高温=随机")
print(f"{'='*60}")

for temp in [0.3, 0.8, 1.5]:
    output = generate("黛玉道：", max_tokens=60, temperature=temp)
    print(f"\n  temp={temp}: {output}")
