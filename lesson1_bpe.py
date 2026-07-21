"""第 1 课：BPE Tokenizer——从零实现字节对编码。

核心算法：
1. 把文本拆成单个字符作为初始 token
2. 统计所有相邻 token 对的出现次数
3. 合并最频繁的那一对
4. 重复 2~3 直到词表达目标大小
"""

import json
import re
from collections import defaultdict


# ══════════════════════════════════════════
# 训练 BPE
# ══════════════════════════════════════════

def get_stats(ids):
    """统计所有相邻 token 对的出现次数。"""
    counts = defaultdict(int)
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts


def merge(ids, pair, new_id):
    """把列表中所有相邻的 (a,b) 替换为 new_id。"""
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def train_bpe(text, vocab_size=6000):
    """
    在给定文本上训练 BPE。
    返回: merges (合并规则), vocab (id→字符串映射)
    """
    print(f"  文本长度: {len(text):,} 字符")

    # ① 初始词表：所有唯一字符 + 一个特殊的 <unk>
    chars = sorted(set(text))
    print(f"  初始字符数: {len(chars)}")

    # id 0 留给特殊 token，1~255 留给单字节（兼容英文），256+ 给中文
    vocab = {i: bytes([i]) for i in range(256)}  # 0~255: 字节级
    char_to_id = {}
    next_id = 256

    # 给每个中文字符分配 id（从 256 开始）
    for ch in sorted(chars):
        char_to_id[ch] = next_id
        vocab[next_id] = ch.encode("utf-8")
        next_id += 1

    # ② 把文本转成初始 token ID 序列
    ids = [char_to_id.get(ch, 0) for ch in text]

    # ③ 反复合并
    num_merges = vocab_size - next_id
    merges = {}  # (a,b) → new_id

    print(f"  目标词表: {vocab_size}, 需合并: {num_merges} 次")
    print(f"  开始合并...（这需要 2~5 分钟）")

    for step in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break

        # 找最频繁的 pair
        best_pair = max(stats, key=stats.get)

        # 分配新 id
        new_id = next_id
        next_id += 1

        # 记录合并规则 + 词表条目
        merges[best_pair] = new_id
        vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]

        # 执行合并
        ids = merge(ids, best_pair, new_id)

        if step % 500 == 0:
            merged_text = vocab[best_pair[0]] + vocab[best_pair[1]]
            print(f"    [{step}/{num_merges}] 合并 {merged_text.decode('utf-8', errors='replace')} "
                  f"({stats[best_pair]} 次) → id {new_id}")

    print(f"  最终词表大小: {len(vocab)}")
    return merges, vocab


# ══════════════════════════════════════════
# 编码 / 解码
# ══════════════════════════════════════════

class BPETokenizer:
    def __init__(self, merges, vocab):
        self.merges = merges   # (a,b) → new_id
        self.vocab = vocab     # id → bytes
        # 反向查找：bytes → id
        self.inverse_vocab = {v: k for k, v in vocab.items()}

    def encode(self, text):
        """文本 → token ID 序列。"""
        # 先转成字节级 id
        ids = []
        for ch in text:
            b = ch.encode("utf-8")
            # 尝试找到这个字节序列的 id
            found = False
            for existing_id, existing_bytes in self.vocab.items():
                if existing_bytes == b and existing_id >= 256:
                    ids.append(existing_id)
                    found = True
                    break
            if not found:
                # 没找到就退回字节级
                for byte in b:
                    ids.append(byte)
        # 应用合并规则（按合并顺序）
        while len(ids) >= 2:
            # 找到可以合并的最早出现的 pair
            min_idx = float("inf")
            best_merge_id = None
            for (a, b), new_id in self.merges.items():
                for i in range(len(ids) - 1):
                    if ids[i] == a and ids[i + 1] == b:
                        if i < min_idx:
                            min_idx = i
                            best_merge_id = new_id
                        break
            if best_merge_id is None:
                break
            ids = ids[:min_idx] + [best_merge_id] + ids[min_idx + 2:]
        return ids

    def decode(self, ids):
        """token ID 序列 → 文本。"""
        result = b""
        for i in ids:
            result += self.vocab.get(i, b"?")
        return result.decode("utf-8", errors="replace")


# ══════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════

if __name__ == "__main__":
    # 读取语料
    with open("corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print(f"📄 语料加载: {len(text):,} 字符\n")

    # 只取前 50 万字符训练 BPE（够用且快）
    train_text = text[:500_000]

    # 训练
    merges, vocab = train_bpe(train_text, vocab_size=6000)

    # 保存
    with open("bpe_merges.json", "w", encoding="utf-8") as f:
        # 把 tuple keys 转成 string
        json.dump({f"{k[0]},{k[1]}": v for k, v in merges.items()}, f)
    with open("bpe_vocab.json", "w", encoding="utf-8") as f:
        json.dump({str(k): list(v) for k, v in vocab.items()}, f)
    print(f"\n💾 BPE 已保存: bpe_merges.json + bpe_vocab.json")

    # ── 测试 ──
    tokenizer = BPETokenizer(merges, vocab)

    tests = [
        "黛玉葬花",
        "人工智能是计算机科学的一个分支",
        "话说天下大势，分久必合，合久必分",
    ]

    print(f"\n{'='*50}")
    print(f"  Tokenizer 测试")
    print(f"{'='*50}")
    for t in tests:
        encoded = tokenizer.encode(t)
        decoded = tokenizer.decode(encoded)
        ratio = len(t) / len(encoded) if encoded else 0
        print(f"  原文: {t}")
        print(f"  Token IDs ({len(encoded)}): {encoded}")
        print(f"  解码: {decoded}")
        print(f"  压缩比: {ratio:.1f} 字/token")
        print()
