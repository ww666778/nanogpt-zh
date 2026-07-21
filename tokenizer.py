"""字符级 Tokenizer——零延迟，直接对汉字编码。

BPE 编码 O(n*m) 太慢。字符级 tokenizer 一次映射 O(n) 完成。
对于 20M 参数小模型来说，字符级已经足够学到模式。
"""
import json


class CharTokenizer:
    def __init__(self, text=None):
        """text 为 None 则从文件加载已有的词表。"""
        if text is not None:
            chars = sorted(set(text))
            self.stoi = {ch: i for i, ch in enumerate(chars)}  # string → id
            self.itos = {i: ch for i, ch in enumerate(chars)}  # id → string
            self.vocab_size = len(chars)
        else:
            self.stoi = {}
            self.itos = {}
            self.vocab_size = 0

    def encode(self, text):
        """文本 → token ID 列表。未知字符用 0。"""
        return [self.stoi.get(ch, 0) for ch in text]

    def decode(self, ids):
        """token ID 列表 → 文本。"""
        return "".join(self.itos.get(i, "?") for i in ids)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stoi": self.stoi, "itos": {str(k): v for k, v in self.itos.items()}}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok.stoi = data["stoi"]
        tok.itos = {int(k): v for k, v in data["itos"].items()}
        tok.vocab_size = len(tok.stoi)
        return tok
