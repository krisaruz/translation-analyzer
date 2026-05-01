# -*- coding: utf-8 -*-
"""语言识别模块 - 基于 GlotLID v3.0"""

import logging
from typing import List, Tuple, Dict
from tqdm import tqdm
import pandas as pd

logger = logging.getLogger(__name__)


class LanguageDetector:
    """语言识别器 - 使用 GlotLID 进行多语言识别"""
    
    def __init__(self, model_name: str = "cis-lmu/glotlid", confidence_threshold: float = 0.6):
        """
        初始化语言识别器
        
        Args:
            model_name: Hugging Face 模型名称
            confidence_threshold: 置信度阈值
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.pipeline = None
        
        logger.info(f"初始化语言识别器: {model_name}")
        self._load_model()
    
    def _load_model(self):
        """加载 GlotLID 模型"""
        try:
            from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
            
            logger.info("正在加载 GlotLID 模型...")
            
            # 加载模型和分词器
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            
            # 创建分类管道
            self.pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=-1  # 使用 CPU，如果有 GPU 可以设置为 0
            )
            
            logger.info("GlotLID 模型加载成功！")
            
        except Exception as e:
            logger.error(f"加载 GlotLID 模型失败: {e}")
            logger.info("尝试使用备用方案: fastText")
            self._load_fasttext_fallback()
    
    def _load_fasttext_fallback(self):
        """备用方案：使用 fastText 进行语言识别"""
        try:
            import fasttext
            import urllib.request
            import os
            
            model_path = "lid.176.bin"
            
            if not os.path.exists(model_path):
                logger.info("下载 fastText 语言识别模型...")
                url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
                urllib.request.urlretrieve(url, model_path)
            
            self.pipeline = fasttext.load_model(model_path)
            self.use_fasttext = True
            logger.info("fastText 模型加载成功！")
            
        except Exception as e:
            logger.error(f"加载 fastText 模型失败: {e}")
            raise RuntimeError("无法加载任何语言识别模型")
    
    def detect_single(self, text: str) -> Tuple[str, float]:
        """
        识别单个文本的语言
        
        Args:
            text: 输入文本
            
        Returns:
            (语言代码, 置信度分数)
        """
        if not text or len(text.strip()) == 0:
            return ("Unknown", 0.0)
        
        try:
            # 使用 GlotLID
            if hasattr(self, 'use_fasttext') and self.use_fasttext:
                # fastText 方式
                predictions = self.pipeline.predict(text.replace('\n', ' '), k=1)
                lang = predictions[0][0].replace('__label__', '')
                score = float(predictions[1][0])
            else:
                # Transformers pipeline 方式
                result = self.pipeline(text[:512], truncation=True)[0]  # 限制长度
                lang = result['label']
                score = result['score']
            
            # 根据置信度阈值判断
            if score < self.confidence_threshold:
                return ("Ambiguous", score)
            
            return (lang, score)
            
        except Exception as e:
            logger.warning(f"语言识别失败: {e}")
            return ("Error", 0.0)
    
    def detect_batch(self, texts: List[str], show_progress: bool = True) -> List[Tuple[str, float]]:
        """
        批量识别语言
        
        Args:
            texts: 文本列表
            show_progress: 是否显示进度条
            
        Returns:
            [(语言代码, 置信度分数), ...]
        """
        results = []
        
        iterator = tqdm(texts, desc="语言识别") if show_progress else texts
        
        for text in iterator:
            lang, score = self.detect_single(text)
            results.append((lang, score))
        
        return results
    
    def analyze_language_distribution(self, texts: List[str]) -> pd.DataFrame:
        """
        分析语言分布
        
        Args:
            texts: 文本列表
            
        Returns:
            语言分布数据框
        """
        logger.info("开始分析语言分布...")
        
        # 批量识别
        results = self.detect_batch(texts)
        
        # 统计
        lang_counts = {}
        confidence_scores = {}
        
        for lang, score in results:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            if lang not in confidence_scores:
                confidence_scores[lang] = []
            confidence_scores[lang].append(score)
        
        # 创建数据框
        total = len(texts)
        df = pd.DataFrame([
            {
                'language': lang,
                'count': count,
                'percentage': count / total * 100,
                'avg_confidence': sum(confidence_scores[lang]) / len(confidence_scores[lang])
            }
            for lang, count in lang_counts.items()
        ])
        
        # 按数量降序排序
        df = df.sort_values('count', ascending=False).reset_index(drop=True)
        
        logger.info(f"识别到 {len(df)} 种语言")
        
        return df
    
    def filter_by_language(self, texts: List[str], target_language: str) -> List[str]:
        """
        按语言过滤文本
        
        Args:
            texts: 文本列表
            target_language: 目标语言代码
            
        Returns:
            过滤后的文本列表
        """
        results = self.detect_batch(texts)
        filtered = [text for text, (lang, _) in zip(texts, results) if lang == target_language]
        
        logger.info(f"语言 '{target_language}' 过滤: {len(texts)} -> {len(filtered)}")
        
        return filtered
