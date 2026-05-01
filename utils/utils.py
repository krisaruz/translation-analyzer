# -*- coding: utf-8 -*-
"""工具函数模块"""

import logging
import time
from functools import wraps
from typing import Callable

logger = logging.getLogger(__name__)


def timer(func: Callable) -> Callable:
    """
    计时装饰器
    
    Args:
        func: 被装饰的函数
        
    Returns:
        包装后的函数
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        elapsed = end_time - start_time
        logger.info(f"{func.__name__} 执行时间: {elapsed:.2f} 秒")
        
        return result
    
    return wrapper


def format_number(num: int) -> str:
    """
    格式化数字，添加千位分隔符
    
    Args:
        num: 数字
        
    Returns:
        格式化后的字符串
    """
    return f"{num:,}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    格式化百分比
    
    Args:
        value: 数值 (0-100)
        decimals: 小数位数
        
    Returns:
        格式化后的字符串
    """
    return f"{value:.{decimals}f}%"


def format_size(size_bytes: int) -> str:
    """
    格式化文件大小
    
    Args:
        size_bytes: 字节数
        
    Returns:
        人类可读的大小字符串
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.2f} PB"


def truncate_text(text: str, max_length: int = 50, suffix: str = '...') -> str:
    """
    截断文本
    
    Args:
        text: 原文本
        max_length: 最大长度
        suffix: 后缀
        
    Returns:
        截断后的文本
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    安全除法，避免除零错误
    
    Args:
        numerator: 分子
        denominator: 分母
        default: 默认值
        
    Returns:
        商或默认值
    """
    try:
        return numerator / denominator if denominator != 0 else default
    except:
        return default


def progress_bar(iterable, desc: str = None, total: int = None):
    """
    简单的进度条
    
    Args:
        iterable: 可迭代对象
        desc: 描述
        total: 总数
        
    Yields:
        元素
    """
    try:
        from tqdm import tqdm
        return tqdm(iterable, desc=desc, total=total)
    except ImportError:
        # 如果没有 tqdm，返回原始迭代器
        return iterable
