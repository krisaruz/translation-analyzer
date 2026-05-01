# -*- coding: utf-8 -*-
"""配置文件 - 翻译数据分析系统"""

import os

class Config:
    """系统配置类"""
    
    # ==================== 路径配置 ====================
    # 项目根目录
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    
    # 数据目录
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    
    # 模型缓存目录
    MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, 'models')
    
    # 输出目录
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
    
    # ==================== 语言识别配置 ====================
    # GlotLID 模型配置
    LANGUAGE_MODEL = "cis-lmu/glotlid"  # Hugging Face 模型名称
    LANGUAGE_CONFIDENCE_THRESHOLD = 0.6  # 置信度阈值
    
    # ==================== 文本向量化配置 ====================
    # BGE-M3 模型配置
    EMBEDDING_MODEL = "BAAI/bge-m3"  # BGE-M3 多语言模型
    EMBEDDING_BATCH_SIZE = 32  # 批处理大小
    EMBEDDING_MAX_LENGTH = 8192  # 最大文本长度
    
    # ==================== 聚类配置 ====================
    # UMAP 降维配置
    UMAP_N_NEIGHBORS = 15  # 邻居数量
    UMAP_N_COMPONENTS = 5  # 降维目标维度
    UMAP_METRIC = 'cosine'  # 距离度量
    UMAP_MIN_DIST = 0.0  # 最小距离
    
    # HDBSCAN 聚类配置
    HDBSCAN_MIN_CLUSTER_SIZE = 10  # 最小聚类大小
    HDBSCAN_MIN_SAMPLES = 5  # 最小样本数
    HDBSCAN_METRIC = 'euclidean'  # 距离度量
    HDBSCAN_CLUSTER_SELECTION_METHOD = 'eom'  # 聚类选择方法
    
    # BERTopic 配置
    BERTOPIC_TOP_N_WORDS = 10  # 每个话题的关键词数量
    BERTOPIC_NR_TOPICS = None  # 话题数量（None 表示自动）
    
    # ==================== 数据处理配置 ====================
    # CSV 处理配置
    CSV_ENCODING = 'utf-8'  # CSV 文件编码
    CSV_CHUNK_SIZE = 10000  # 分块读取大小
    TARGET_COLUMN = 'ai_request_content'  # 目标列名
    
    # 文本预处理配置
    MIN_TEXT_LENGTH = 2  # 最小文本长度（大于2个字符）
    MAX_TEXT_LENGTH = 3000  # 最大文本长度（3000字符以下）
    
    # ==================== 可视化配置 ====================
    PLOT_DPI = 300  # 图片分辨率
    PLOT_FIGSIZE = (12, 8)  # 图片尺寸
    PLOT_STYLE = 'seaborn-v0_8-darkgrid'  # 绘图风格
    
    # ==================== 日志配置 ====================
    LOG_LEVEL = 'INFO'  # 日志级别
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    @classmethod
    def create_directories(cls):
        """创建必要的目录"""
        for directory in [cls.DATA_DIR, cls.MODEL_CACHE_DIR, cls.OUTPUT_DIR]:
            os.makedirs(directory, exist_ok=True)
    
    @classmethod
    def get_output_path(cls, filename):
        """获取输出文件路径"""
        return os.path.join(cls.OUTPUT_DIR, filename)
