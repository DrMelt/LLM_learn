from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chardet
import ebooklib
from bs4 import BeautifulSoup
from ebooklib import epub

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".txt", ".epub"})


def read_epub_content(book: epub.EpubBook) -> str:
    """提取 epub 中所有 item 的纯文本，item 之间以换行分隔。"""
    content = ""
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT and isinstance(
            item, epub.EpubHtml
        ):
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

    except Exception as e:  # noqa: BLE001
        print(f"无法读取文件 {file_path}，错误: {e}")
    return ""


def iter_file_texts(folder_path: Path) -> Iterator[tuple[Path, str]]:
    """按路径顺序读取目录下的 TXT 与 EPUB 文件，跳过空内容。"""
    paths = sorted(
        path
        for path in folder_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    # 并行读取文件，IO 密集型任务用线程池即可
    with ThreadPoolExecutor() as exe:
        for path, content in zip(paths, exe.map(read_file, paths)):
            if content:
                yield path, content
