"""第 0 课：下载中文语料——古文 + 百科，组合成训练数据。"""
import os
import re
import requests

CORPUS_FILE = "corpus.txt"


def download_book(url, name):
    """下载一本书，清洗文本。"""
    try:
        print(f"  下载 {name}...")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        text = r.content.decode("utf-8", errors="replace")

        # 去 Project Gutenberg 头尾
        start = text.find("*** START")
        end = text.find("*** END")
        if start != -1:
            start = text.find("\n", start) + 1
        if end != -1:
            text = text[start:end]

        # 清洗
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = "\n".join(line for line in text.split("\n") if len(line.strip()) > 10)

        print(f"    → {len(text):,} 字符")
        return text
    except Exception as e:
        print(f"    → 失败: {e}")
        return ""


def main():
    corpus_parts = []

    # 中文古典名著（Project Gutenberg，公版）
    books = [
        ("https://www.gutenberg.org/cache/epub/24264/pg24264.txt", "红楼梦"),
        ("https://www.gutenberg.org/cache/epub/23962/pg23962.txt", "西游记"),
        ("https://www.gutenberg.org/cache/epub/24046/pg24046.txt", "三国演义"),
        ("https://www.gutenberg.org/cache/epub/24047/pg24047.txt", "水浒传"),
    ]

    for url, name in books:
        text = download_book(url, name)
        if text:
            corpus_parts.append(text)

    # 如果古腾堡不够，加上本地 RAG 文档
    total = sum(len(p) for p in corpus_parts)
    if total < 2_000_000:
        rag_docs = os.path.join("..", "rag-system", "docs")
        if os.path.exists(rag_docs):
            for f in sorted(os.listdir(rag_docs)):
                if f.endswith(".md"):
                    with open(os.path.join(rag_docs, f), encoding="utf-8") as fp:
                        content = re.sub(r"#+ |```[^`]*```|`[^`]*`", "", fp.read())
                        if len(content) > 500:
                            corpus_parts.append(content.strip())

    # 合并
    corpus = "\n\n".join(corpus_parts)
    total_chars = len(corpus)
    unique_chars = len(set(corpus))

    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        f.write(corpus)

    print(f"\n{'='*50}")
    print(f"  语料已保存: {CORPUS_FILE}")
    print(f"  总字符数: {total_chars:,}")
    print(f"  唯一字符: {unique_chars}")
    print(f"  约合 token: ~{total_chars // 2:,}")
    print(f"  够训一个 {total_chars // 20000000}0M 参数的模型")
    print(f"{'='*50}")
    print(f"\n  预览:\n  {corpus[:300]}...")


if __name__ == "__main__":
    main()
