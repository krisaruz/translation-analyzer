# -*- coding: utf-8 -*-
"""数据处理模块 - 核心处理流程"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path

from config import Config
from language_detector import LanguageDetector
from text_embedder import TextEmbedder
from topic_clusterer import TopicClusterer

logger = logging.getLogger(__name__)


class TranslationDataProcessor:
    """翻译数据处理器 - 完整的分析流程"""
    
    def __init__(self, config: Config = None):
        """
        初始化数据处理器
        
        Args:
            config: 配置对象
        """
        self.config = config or Config()
        self.df = None
        self.texts = None
        self.languages = None
        self.language_scores = None
        self.embeddings = None
        self.topics = None
        
        # 初始化子模块
        self.language_detector = None
        self.text_embedder = None
        self.topic_clusterer = None
        
        logger.info("翻译数据处理器初始化完成")
    
    def load_data(self, csv_path: str, column_name: str = None) -> pd.DataFrame:
        """
        加载 CSV 数据
        
        Args:
            csv_path: CSV 文件路径
            column_name: 目标列名
            
        Returns:
            数据框
        """
        column_name = column_name or self.config.TARGET_COLUMN
        
        logger.info(f"正在加载数据: {csv_path}")
        
        try:
            # 尝试不同的编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            
            for encoding in encodings:
                try:
                    self.df = pd.read_csv(csv_path, encoding=encoding)
                    logger.info(f"成功使用编码 '{encoding}' 加载数据")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("无法使用任何支持的编码读取文件")
            
            # 检查目标列是否存在
            if column_name not in self.df.columns:
                logger.error(f"列 '{column_name}' 不存在")
                logger.info(f"可用列: {', '.join(self.df.columns)}")
                raise ValueError(f"列 '{column_name}' 不存在")
            
            # 提取文本列
            self.texts = self.df[column_name].fillna('').astype(str).tolist()
            
            logger.info(f"数据加载完成！共 {len(self.texts)} 条记录")
            logger.info(f"数据框形状: {self.df.shape}")
            
            return self.df
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            raise
    
    def preprocess_texts(self) -> List[str]:
        """
        预处理文本
        
        Returns:
            处理后的文本列表
        """
        if self.texts is None:
            raise ValueError("请先加载数据")
        
        logger.info("开始预处理文本...")
        
        # 去除空文本
        original_count = len(self.texts)
        self.texts = [t.strip() for t in self.texts if t and len(t.strip()) > 0]
        
        # 长度过滤
        self.texts = [
            t for t in self.texts 
            if self.config.MIN_TEXT_LENGTH <= len(t) <= self.config.MAX_TEXT_LENGTH
        ]
        
        logger.info(f"预处理完成: {original_count} -> {len(self.texts)} 条")
        
        return self.texts
    
    def detect_languages(self) -> pd.DataFrame:
        """
        识别文本语言
        
        Returns:
            语言分布数据框
        """
        if self.texts is None:
            raise ValueError("请先加载数据")
        
        logger.info("="*60)
        logger.info("第一阶段：语言识别")
        logger.info("="*60)
        
        # 初始化语言识别器
        self.language_detector = LanguageDetector(
            model_name=self.config.LANGUAGE_MODEL,
            confidence_threshold=self.config.LANGUAGE_CONFIDENCE_THRESHOLD
        )
        
        # 批量识别
        results = self.language_detector.detect_batch(self.texts)
        
        # 提取语言和置信度
        self.languages = [lang for lang, _ in results]
        self.language_scores = [score for _, score in results]
        
        # 分析语言分布
        lang_dist = self.language_detector.analyze_language_distribution(self.texts)
        
        # 保存结果
        output_path = self.config.get_output_path('language_distribution.csv')
        lang_dist.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"语言分布已保存到: {output_path}")
        
        # 显示 Top 10
        logger.info("\n语言分布 Top 10:")
        for idx, row in lang_dist.head(10).iterrows():
            logger.info(f"  {row['language']:15} | {row['count']:6} | {row['percentage']:6.2f}% | 置信度: {row['avg_confidence']:.3f}")
        
        return lang_dist
    
    def generate_embeddings(self) -> np.ndarray:
        """
        生成文本向量
        
        Returns:
            向量矩阵
        """
        if self.texts is None:
            raise ValueError("请先加载数据")
        
        logger.info("="*60)
        logger.info("第二阶段：文本向量化")
        logger.info("="*60)
        
        # 初始化向量化器
        self.text_embedder = TextEmbedder(
            model_name=self.config.EMBEDDING_MODEL,
            batch_size=self.config.EMBEDDING_BATCH_SIZE
        )
        
        # 生成向量
        self.embeddings = self.text_embedder.encode_batch(self.texts)
        
        logger.info(f"向量生成完成！形状: {self.embeddings.shape}")
        
        return self.embeddings
    
    def cluster_topics(self) -> List[int]:
        """
        聚类话题
        
        Returns:
            话题标签列表
        """
        if self.texts is None or self.embeddings is None:
            raise ValueError("请先加载数据并生成向量")
        
        logger.info("="*60)
        logger.info("第三阶段：话题聚类")
        logger.info("="*60)
        
        # 初始化聚类器
        self.topic_clusterer = TopicClusterer(
            min_cluster_size=self.config.HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=self.config.HDBSCAN_MIN_SAMPLES,
            n_neighbors=self.config.UMAP_N_NEIGHBORS,
            n_components=self.config.UMAP_N_COMPONENTS
        )
        
        # 聚类
        self.topics, _ = self.topic_clusterer.fit_transform(self.texts, self.embeddings)
        
        # 获取话题信息
        topic_info = self.topic_clusterer.get_topic_info()
        
        # 保存话题信息
        output_path = self.config.get_output_path('topic_info.csv')
        topic_info.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"话题信息已保存到: {output_path}")
        
        # 显示话题摘要
        logger.info("\n话题摘要 (Top 10):")
        for idx, row in topic_info.head(10).iterrows():
            if row['Topic'] == -1:
                logger.info(f"  话题 {row['Topic']:3} (离群点) | 数量: {row['Count']:5}")
            else:
                logger.info(f"  话题 {row['Topic']:3} | 数量: {row['Count']:5} | {row['Name']}")
        
        return self.topics
    
    def analyze_language_topics(self) -> pd.DataFrame:
        """
        分析每种语言下的话题分布
        
        Returns:
            语言-话题分布数据框
        """
        if self.languages is None or self.topics is None:
            raise ValueError("请先完成语言识别和话题聚类")
        
        logger.info("="*60)
        logger.info("综合分析：语言 × 话题分布")
        logger.info("="*60)
        
        # 分析
        lang_topic_dist = self.topic_clusterer.analyze_language_topics(
            self.texts, self.languages, self.topics
        )
        
        # 保存结果
        output_path = self.config.get_output_path('language_topic_distribution.csv')
        lang_topic_dist.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"语言-话题分布已保存到: {output_path}")
        
        return lang_topic_dist
    
    def generate_report(self) -> Dict:
        """
        生成完整报告
        
        Returns:
            报告字典
        """
        logger.info("="*60)
        logger.info("生成分析报告")
        logger.info("="*60)
        
        # 创建完整数据框
        result_df = pd.DataFrame({
            'text': self.texts,
            'language': self.languages,
            'language_confidence': self.language_scores,
            'topic': self.topics
        })
        
        # 添加话题关键词
        result_df['topic_keywords'] = result_df['topic'].apply(
            lambda t: ', '.join([w for w, _ in self.topic_clusterer.get_topic_keywords(t, top_n=5)])
        )
        
        # 保存完整结果
        output_path = self.config.get_output_path('complete_analysis.csv')
        result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"完整分析结果已保存到: {output_path}")
        
        # 生成统计报告
        report = {
            'total_texts': len(self.texts),
            'num_languages': len(set(self.languages)),
            'num_topics': len(set(self.topics)) - (1 if -1 in self.topics else 0),
            'outliers': sum(1 for t in self.topics if t == -1),
            'top_languages': pd.Series(self.languages).value_counts().head(10).to_dict(),
            'top_topics': pd.Series(self.topics).value_counts().head(10).to_dict()
        }
        
        # 打印报告
        logger.info("\n分析报告摘要:")
        logger.info(f"  总文本数: {report['total_texts']}")
        logger.info(f"  识别语言数: {report['num_languages']}")
        logger.info(f"  发现话题数: {report['num_topics']}")
        logger.info(f"  离群点数: {report['outliers']}")
        
        return report
    
    def run_full_pipeline(self, csv_path: str, column_name: str = None) -> Dict:
        """
        运行完整分析流程
        
        Args:
            csv_path: CSV 文件路径
            column_name: 目标列名
            
        Returns:
            分析报告
        """
        try:
            # 创建输出目录
            self.config.create_directories()
            
            # 1. 加载数据
            self.load_data(csv_path, column_name)
            
            # 2. 预处理
            self.preprocess_texts()
            
            # 3. 语言识别
            self.detect_languages()
            
            # 4. 文本向量化
            self.generate_embeddings()
            
            # 5. 话题聚类
            self.cluster_topics()
            
            # 6. 综合分析
            self.analyze_language_topics()
            
            # 7. 生成报告
            report = self.generate_report()
            
            logger.info("="*60)
            logger.info("分析流程全部完成！")
            logger.info("="*60)
            
            return report
            
        except Exception as e:
            logger.error(f"处理流程出错: {e}")
            raise
