import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import chardet
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup


def read_epub_content(book: epub.EpubBook):
    content = ""
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
            try:
                # 使用 BeautifulSoup 解析 HTML 内容
                soup = BeautifulSoup(item.get_body_content(), "html.parser")
                # 提取纯文本内容
                content += soup.get_text()
                content += "\n"

            except UnicodeDecodeError:
                print(f"无法解码文件 {item.file_name}，跳过该文件")
    return content


def detect_encoding(file_path: Path, nbytes: int = 8192):
    # 只读前几个 KB 来猜测编码，chardet 对整个大文件没有必要
    with open(file_path, "rb") as f:
        raw = f.read(nbytes)
    return chardet.detect(raw).get("encoding", "utf-8")


def read_file(file_path: Path) -> str:
    try:
        ext = file_path.suffix.lower()
        if ext == ".txt":
            enc = detect_encoding(file_path)
            with open(file_path, "r", encoding=enc, errors="replace") as infile:
                return infile.read()

        elif ext == ".epub":
            book = epub.read_epub(file_path)
            return read_epub_content(book)

    except Exception as e:
        print(f"无法读取文件 {file_path}，错误: {e}")
    return ""


def read_files(folder_path: Path, train_p: float = 0.9):
    train_chunks: list[str] = []
    val_chunks: list[str] = []
    paths: list[Path] = []
    for root, _, files in os.walk(folder_path):
        for fn in files:
            paths.append(Path(root) / fn)

    # 并行读取文件，IO 密集型任务用线程池即可
    with ThreadPoolExecutor() as exe:
        futures = {exe.submit(read_file, p): p for p in paths}
        for fut in as_completed(futures):
            content = fut.result()
            if not content:
                continue
            split_idx = int(len(content) * train_p)
            train_chunks.append(content[:split_idx])
            val_chunks.append(content[split_idx:])
    sep = "<file_split/>"
    return sep.join(train_chunks), sep.join(val_chunks)