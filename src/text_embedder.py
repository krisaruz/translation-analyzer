# -*- coding: utf-8 -*-
"""文本向量化模块 - 基于 BGE-M3"""

import logging
from typing import List
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class TextEmbedder:
    """文本向量化器 - 使用 BGE-M3 生成高质量多语言向量"""
    
    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 32):
        """
        初始化文本向量化器
        
        Args:
            model_name: 模型名称
            batch_size: 批处理大小
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = None
        
        logger.info(f"初始化文本向量化器: {model_name}")
        self._load_model()
    
    def _load_model(self):
        """加载 BGE-M3 模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info("正在加载 BGE-M3 模型...")
            logger.info("首次运行会自动下载模型，请耐心等待...")
            
            # 加载模型
            self.model = SentenceTransformer(
                self.model_name,
                device='cpu'  # 使用 CPU，如果有 GPU 可以改为 'cuda'
            )
            
            logger.info("BGE-M3 模型加载成功！")
            
        except Exception as e:
            logger.error(f"加载 BGE-M3 模型失败: {e}")
            logger.info("尝试使用备用模型...")
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """备用方案：使用较小的多语言模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            # 使用较小的多语言模型作为备用
            fallback_model = "paraphrase-multilingual-MiniLM-L12-v2"
            logger.info(f"正在加载备用模型: {fallback_model}")
            
            self.model = SentenceTransformer(fallback_model, device='cpu')
            logger.info("备用模型加载成功！")
            
        except Exception as e:
            logger.error(f"加载备用模型失败: {e}")
            raise RuntimeError("无法加载任何向量化模型")
    
    def encode_single(self, text: str) -> np.ndarray:
        """
        对单个文本进行向量化
        
        Args:
            text: 输入文本
            
        Returns:
            文本向量
        """
        if not text or len(text.strip()) == 0:
            # 返回零向量
            return np.zeros(self.model.get_sentence_embedding_dimension())
        
        try:
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True  # 归一化向量
            )
            return embedding
            
        except Exception as e:
            logger.warning(f"文本向量化失败: {e}")
            return np.zeros(self.model.get_sentence_embedding_dimension())
    
    def encode_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        批量文本向量化
        
        Args:
            texts: 文本列表
            show_progress: 是否显示进度条
            
        Returns:
            向量矩阵 (n_samples, embedding_dim)
        """
        logger.info(f"开始向量化 {len(texts)} 条文本...")
        
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            
            logger.info(f"向量化完成！向量维度: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"批量向量化失败: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """获取向量维度"""
        return self.model.get_sentence_embedding_dimension()
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        计算两个文本的相似度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            余弦相似度 (0-1)
        """
        emb1 = self.encode_single(text1)
        emb2 = self.encode_single(text2)
        
        # 计算余弦相似度
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        
        return float(similarity)
