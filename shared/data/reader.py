import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import chardet
import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub


def read_epub_content(book: epub.EpubBook) -> str:
    """提取 epub 中所有 item 的纯文本，item 之间以换行分隔。"""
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


def detect_encoding(file_path: Path, nbytes: int = 8192) -> str:
    # 只读前几个 KB 检测编码，不需要读取整个大文件
    with open(file_path, "rb") as f:
        raw = f.read(nbytes)
    return chardet.detect(raw).get("encoding") or "utf-8"


def read_file(file_path: Path) -> str:
    """按后缀读取文件：.txt 使用检测到的编码，.epub 提取正文，其他后缀返回空字符串。"""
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


def read_files(folder_path: Path, train_p: float = 0.9) -> tuple[str, str]:
    """递归读取目录下所有文件，按字符比例切分为训练与验证文本。

    每个文件前 ``train_p`` 比例的字符进入训练集，其余进入验证集；
    片段之间用 ``<file_split/>`` 连接，读取失败或内容为空的文件被跳过。
    """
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
