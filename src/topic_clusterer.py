# -*- coding: utf-8 -*-
"""话题聚类模块 - 基于 BERTopic"""

import logging
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)


class TopicClusterer:
    """话题聚类器 - 使用 BERTopic 进行场景聚类"""
    
    def __init__(self, 
                 min_cluster_size: int = 10,
                 min_samples: int = 5,
                 n_neighbors: int = 15,
                 n_components: int = 5):
        """
        初始化话题聚类器
        
        Args:
            min_cluster_size: HDBSCAN 最小聚类大小
            min_samples: HDBSCAN 最小样本数
            n_neighbors: UMAP 邻居数
            n_components: UMAP 降维维度
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.topic_model = None
        
        logger.info("初始化话题聚类器")
        self._create_model()
    
    def _create_model(self):
        """创建 BERTopic 模型"""
        try:
            from bertopic import BERTopic
            from umap import UMAP
            from hdbscan import HDBSCAN
            from sklearn.feature_extraction.text import CountVectorizer
            from bertopic.representation import KeyBERTInspired
            
            logger.info("正在构建 BERTopic 管道...")
            
            # 1. UMAP 降维
            umap_model = UMAP(
                n_neighbors=self.n_neighbors,
                n_components=self.n_components,
                metric='cosine',
                min_dist=0.0,
                random_state=42
            )
            
            # 2. HDBSCAN 聚类
            hdbscan_model = HDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                metric='euclidean',
                cluster_selection_method='eom',
                prediction_data=True
            )
            
            # 3. 向量化器（用于提取话题关键词）
            vectorizer_model = CountVectorizer(
                max_features=1000,
                ngram_range=(1, 2),
                stop_words=None  # 多语言场景，不使用停用词
            )
            
            # 4. 话题表征（使用 KeyBERT 提取关键词）
            representation_model = KeyBERTInspired()
            
            # 创建 BERTopic 模型
            self.topic_model = BERTopic(
                umap_model=umap_model,
                hdbscan_model=hdbscan_model,
                vectorizer_model=vectorizer_model,
                representation_model=representation_model,
                top_n_words=10,
                verbose=True,
                calculate_probabilities=False  # 加速处理
            )
            
            logger.info("BERTopic 模型构建成功！")
            
        except Exception as e:
            logger.error(f"构建 BERTopic 模型失败: {e}")
            raise
    
    def fit_transform(self, texts: List[str], embeddings: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """
        训练模型并进行话题分配
        
        Args:
            texts: 文本列表
            embeddings: 文本向量矩阵
            
        Returns:
            (话题标签列表, 话题概率矩阵)
        """
        logger.info(f"开始聚类 {len(texts)} 条文本...")
        
        try:
            # 使用预计算的向量进行聚类
            topics, probs = self.topic_model.fit_transform(texts, embeddings)
            
            # 统计话题分布
            unique_topics = set(topics)
            logger.info(f"聚类完成！发现 {len(unique_topics)} 个话题")
            
            # 显示话题统计
            topic_counts = pd.Series(topics).value_counts()
            logger.info(f"最大话题包含 {topic_counts.max()} 条文本")
            logger.info(f"离群点数量: {(pd.Series(topics) == -1).sum()}")
            
            return topics, probs
            
        except Exception as e:
            logger.error(f"聚类失败: {e}")
            raise
    
    def get_topic_info(self) -> pd.DataFrame:
        """
        获取话题信息
        
        Returns:
            话题信息数据框
        """
        if self.topic_model is None:
            raise ValueError("模型未训练，请先调用 fit_transform")
        
        return self.topic_model.get_topic_info()
    
    def get_topic_keywords(self, topic_id: int, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        获取指定话题的关键词
        
        Args:
            topic_id: 话题 ID
            top_n: 返回前 N 个关键词
            
        Returns:
            [(关键词, 权重), ...]
        """
        if self.topic_model is None:
            raise ValueError("模型未训练，请先调用 fit_transform")
        
        topic = self.topic_model.get_topic(topic_id)
        return topic[:top_n] if topic else []
    
    def get_representative_docs(self, topic_id: int, n_docs: int = 5) -> List[str]:
        """
        获取话题的代表性文档
        
        Args:
            topic_id: 话题 ID
            n_docs: 返回文档数量
            
        Returns:
            代表性文档列表
        """
        if self.topic_model is None:
            raise ValueError("模型未训练，请先调用 fit_transform")
        
        try:
            docs = self.topic_model.get_representative_docs(topic_id)
            return docs[:n_docs] if docs else []
        except:
            return []
    
    def visualize_topics(self, output_path: str = None):
        """
        可视化话题分布
        
        Args:
            output_path: 输出文件路径
        """
        if self.topic_model is None:
            raise ValueError("模型未训练，请先调用 fit_transform")
        
        try:
            fig = self.topic_model.visualize_topics()
            
            if output_path:
                fig.write_html(output_path)
                logger.info(f"话题可视化已保存到: {output_path}")
            
            return fig
            
        except Exception as e:
            logger.warning(f"可视化失败: {e}")
            return None
    
    def analyze_language_topics(self, texts: List[str], languages: List[str], 
                                topics: List[int]) -> pd.DataFrame:
        """
        分析每种语言下的话题分布
        
        Args:
            texts: 文本列表
            languages: 语言列表
            topics: 话题列表
            
        Returns:
            语言-话题分布数据框
        """
        logger.info("分析语言-话题分布...")
        
        # 创建数据框
        df = pd.DataFrame({
            'text': texts,
            'language': languages,
            'topic': topics
        })
        
        # 统计每种语言下的话题分布
        lang_topic_dist = df.groupby(['language', 'topic']).size().reset_index(name='count')
        
        # 计算每种语言的总数
        lang_totals = df.groupby('language').size().reset_index(name='total')
        
        # 合并并计算百分比
        result = lang_topic_dist.merge(lang_totals, on='language')
        result['percentage'] = result['count'] / result['total'] * 100
        
        # 添加话题关键词
        result['topic_keywords'] = result['topic'].apply(
            lambda t: ', '.join([w for w, _ in self.get_topic_keywords(t, top_n=5)])
        )
        
        logger.info(f"分析完成！涉及 {result['language'].nunique()} 种语言")
        
        return result
