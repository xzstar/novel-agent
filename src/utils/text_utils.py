"""
文本工具函数

通用文本处理工具。
"""

import re


def count_chinese_chars(text: str) -> int:
    """统计中文字符数"""
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def count_words(text: str) -> int:
    """
    统计字数（中文按字计，英文按空格分词计）
    这是网文行业常用的字数计算方式
    """
    chinese = count_chinese_chars(text)
    # 移除中文后统计英文单词
    no_chinese = re.sub(r"[\u4e00-\u9fff]", " ", text)
    english = len(no_chinese.split())
    return chinese + english


def truncate_to_tokens(text: str, max_tokens: int, ratio: float = 2.0) -> str:
    """
    粗略截断文本到指定 token 数

    Args:
        text: 输入文本
        max_tokens: 最大 token 数
        ratio: 中文字符到 token 的转换比率（默认1字≈2token）
    """
    max_chars = int(max_tokens / ratio)
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def clean_llm_json_output(text: str) -> str:
    """清理 LLM 输出中的 JSON"""
    # 移除 markdown 代码块标记
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def split_into_paragraphs(text: str, min_length: int = 50) -> list[str]:
    """
    将文本按段落分割

    Args:
        text: 输入文本
        min_length: 最小段落长度
    """
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if len(p.strip()) >= min_length]


def format_chapter_title(volume: int, chapter: int, title: str) -> str:
    """格式化章节标题"""
    return f"第{volume}卷 第{chapter}章 {title}"
