# -*- coding: utf-8 -*-
"""
完整分析流程 - 严格按照开发文档要求

第一阶段：GlotLID v3.0 语言识别
第二阶段：BGE-M3 文本向量化
第三阶段：BERTopic 话题聚类
"""

import os
# 性能优化：设置torch使用多核CPU
os.environ['OMP_NUM_THREADS'] = '16'  # 根据你的CPU核心数调整
os.environ['MKL_NUM_THREADS'] = '16'
os.environ['OPENBLAS_NUM_THREADS'] = '16'

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import sys
from tqdm import tqdm
import torch

# 设置torch线程数
torch.set_num_threads(16)  # 根据你的CPU核心数调整

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('full_pipeline.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


class GlotLIDDetector:
    """第一阶段：GlotLID v3.0 语言识别器"""
    
    def __init__(self, model_name="cis-lmu/glotlid", confidence_threshold=0.6):
        """
        初始化 GlotLID 语言识别器
        
        Args:
            model_name: GlotLID 模型名称
            confidence_threshold: 置信度阈值（开发文档要求：0.6）
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.pipeline = None
        
        # 方案三：启发式预过滤器 - 停用词检测
        self.stopwords = {
            'eng': {'the', 'and', 'is', 'of', 'to', 'in', 'a', 'for', 'that', 'with', 
                   'as', 'on', 'be', 'are', 'by', 'at', 'from', 'or', 'an', 'this'},
            'fra': {'le', 'la', 'les', 'de', 'et', 'est', 'dans', 'pour', 'que', 'une',
                   'des', 'du', 'en', 'au', 'sur', 'par', 'sont', 'avec'},
            'spa': {'el', 'la', 'de', 'y', 'es', 'en', 'los', 'las', 'del', 'para',
                   'un', 'una', 'con', 'por', 'se', 'al', 'lo'},
            'deu': {'der', 'die', 'das', 'und', 'ist', 'in', 'den', 'von', 'zu', 'mit',
                   'auf', 'für', 'ein', 'eine', 'werden', 'im', 'des'}
        }
        
        # 方案一：闭集约束 - 主要关注的语言（翻译业务常见）
        self.focus_languages = [
            '__label__eng_Latn',  # 英语
            '__label__cmn_Hani',  # 中文
            '__label__jpn_Jpan',  # 日语
            '__label__kor_Hang',  # 韩语
            '__label__fra_Latn',  # 法语
            '__label__spa_Latn',  # 西班牙语
            '__label__deu_Latn',  # 德语
            '__label__rus_Cyrl',  # 俄语
            '__label__arb_Arab',  # 阿拉伯语
            '__label__por_Latn',  # 葡萄牙语
        ]
        
        logger.info("="*70)
        logger.info("第一阶段：GlotLID v3.0 语言识别")
        logger.info("="*70)
        logger.info(f"模型: {model_name}")
        logger.info(f"置信度阈值: {confidence_threshold}")
        logger.info(f"英文误判修正: 启用")
        
        self._load_model()
    
    def _heuristic_language_detect(self, text):
        """
        方案三：启发式预过滤器 - 基于停用词的快速检测
        
        在调用GlotLID之前，先用停用词快速判断（开发文档7.3）
        
        Args:
            text: 文本内容
            
        Returns:
            str or None: 如果能确定语言返回语言代码，否则返回None
        """
        text_lower = text.lower()
        words = [w.strip('.,;:!?()[]{}') for w in text_lower.split()]
        
        if len(words) < 5:
            return None  # 太短，无法判断
        
        # 统计每种语言的停用词命中数
        scores = {}
        for lang, stopwords in self.stopwords.items():
            count = sum(1 for word in words if word in stopwords)
            if count > 0:
                scores[lang] = count / len(words)
        
        if not scores:
            return None
        
        # 如果某种语言的停用词密度 > 0.3，直接判定
        max_lang = max(scores.items(), key=lambda x: x[1])
        if max_lang[1] > 0.3:
            lang_map = {
                'eng': 'eng_Latn',
                'fra': 'fra_Latn',
                'spa': 'spa_Latn',
                'deu': 'deu_Latn'
            }
            return lang_map.get(max_lang[0])
        
        return None
    
    def _load_model(self):
        """加载 GlotLID 模型（使用FastText方式从Hugging Face加载）"""
        try:
            import fasttext
            from huggingface_hub import hf_hub_download
            import os
            
            logger.info("正在加载 GlotLID 语言识别模型...")
            logger.info("使用 FastText 方式加载 GlotLID v3")
            
            # 方式1：从本地Hugging Face仓库中找.bin文件
            local_repo_path = "/kas-model/100911/107516"  # 修改这里：你的GlotLID模型路径
            
            if os.path.exists(local_repo_path):
                logger.info(f"从本地仓库加载: {local_repo_path}")
                
                # 查找.bin文件
                bin_files = []
                for file in os.listdir(local_repo_path):
                    if file.endswith('.bin'):
                        bin_files.append(file)
                
                if bin_files:
                    # 优先使用 model_v3.bin 或 model.bin
                    model_file = None
                    for preferred in ['model_v3.bin', 'model.bin']:
                        if preferred in bin_files:
                            model_file = preferred
                            break
                    
                    if not model_file:
                        model_file = bin_files[0]  # 使用第一个.bin文件
                    
                    model_path = os.path.join(local_repo_path, model_file)
                    logger.info(f"找到模型文件: {model_file}")
                else:
                    raise FileNotFoundError(f"在 {local_repo_path} 中未找到 .bin 文件")
            else:
                # 方式2：如果本地没有，从Hugging Face下载
                logger.info("本地模型不存在，尝试从 Hugging Face Hub 下载...")
                model_path = hf_hub_download(
                    repo_id="cis-lmu/glotlid",
                    filename="model_v3.bin",
                    cache_dir=None
                )
                logger.info(f"模型已下载至: {model_path}")
            
            # 使用FastText加载模型
            logger.info(f"正在加载 FastText 模型: {model_path}")
            self.model = fasttext.load_model(model_path)
            self.use_fasttext = True
            
            logger.info("="*70)
            logger.info("GlotLID 模型加载成功（FastText格式）！")
            logger.info(f"模型路径: {model_path}")
            logger.info("="*70)
            
        except Exception as e:
            logger.error(f"加载GlotLID模型失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise RuntimeError(f"无法加载GlotLID模型: {e}")
    
    def detect(self, texts, batch_size=32):
        """
        批量识别语言（使用FastText）
        
        Args:
            texts: 文本列表
            batch_size: 批处理大小（fasttext不使用batch，此参数无效）
            
        Returns:
            [(语言代码, 置信度), ...]
        """
        logger.info(f"开始识别 {len(texts)} 条文本的语言...")
        
        results = []
        
        # FastText 逐条识别
        for text in tqdm(texts, desc="GlotLID语言识别"):
            if not text or len(text.strip()) == 0:
                results.append(("Unknown", 0.0))
                continue
            
            try:
                # 方案三：启发式预过滤器 - 先用停用词快速检测
                heuristic_lang = self._heuristic_language_detect(text)
                
                if heuristic_lang:
                    # 停用词检测成功，直接使用（置信度设为0.95）
                    results.append((heuristic_lang, 0.95))
                else:
                    # 方案一：闭集约束 - 只在主要语言中预测
                    text_clean = text.replace('\n', ' ').replace('\r', ' ')
                    
                    # 使用闭集约束（只在翻译业务常见语言中选择）
                    labels, probabilities = self.model.predict(
                        text_clean, 
                        k=len(self.focus_languages),  # 返回所有焦点语言的得分
                    )
                    
                    # 过滤：只保留焦点语言
                    valid_results = []
                    for label, prob in zip(labels, probabilities):
                        if label in self.focus_languages:
                            valid_results.append((label.replace('__label__', ''), float(prob)))
                    
                    if valid_results:
                        # 取得分最高的
                        lang, score = valid_results[0]
                        
                        # 方案二：严格的置信度要求 - 不确定的直接标记为过滤
                        high_resource_langs = ['eng_Latn', 'fra_Latn', 'spa_Latn', 'deu_Latn']
                        if lang in high_resource_langs:
                            required_threshold = 0.80  # 高资源语言要求80%置信度
                        else:
                            required_threshold = 0.70  # 其他语言要求70%置信度
                        
                        if score < required_threshold:
                            results.append(("FILTERED_LOW_CONFIDENCE", score))  # 标记为待过滤
                        else:
                            results.append((lang, score))
                    else:
                        # 如果焦点语言都没匹配，不进行全语言预测，直接过滤
                        # 避免误判为罕见语言
                        results.append(("FILTERED_NO_MATCH", 0.0))
                    
            except Exception as e:
                results.append(("Error", 0.0))
        
        # 统计
        lang_dist = {}
        for lang, score in results:
            lang_dist[lang] = lang_dist.get(lang, 0) + 1
        
        logger.info(f"识别完成！发现 {len(lang_dist)} 种语言")
        logger.info("语言分布（Top 10）:")
        for lang, count in sorted(lang_dist.items(), key=lambda x: x[1], reverse=True)[:10]:
            pct = count / len(results) * 100
            logger.info(f"  {lang:20} {count:8} ({pct:6.2f}%)")
        
        return results


class BGEM3Embedder:
    """第二阶段：BGE-M3 文本向量化"""
    
    def __init__(self, model_name="BAAI/bge-m3", batch_size=32):
        """
        初始化 BGE-M3 向量化器
        
        Args:
            model_name: BGE-M3 模型名称
            batch_size: 批处理大小
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = None
        
        logger.info("")
        logger.info("="*70)
        logger.info("第二阶段：BGE-M3 文本向量化")
        logger.info("="*70)
        logger.info(f"模型: {model_name}")
        logger.info(f"批处理大小: {batch_size}")
        
        self._load_model()
    
    def _load_model(self):
        """加载 BGE-M3 模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info("正在加载 BGE-M3 模型...")
            logger.info("首次运行会自动下载模型（约2GB），请耐心等待...")
            
            self.model = SentenceTransformer(
                self.model_name,
                device='cpu'
            )
            
            logger.info("BGE-M3 模型加载成功！")
            logger.info(f"向量维度: {self.model.get_sentence_embedding_dimension()}")
            
        except Exception as e:
            logger.error(f"加载 BGE-M3 模型失败: {e}")
            raise RuntimeError(f"无法加载 BGE-M3 模型: {e}")
    
    def encode(self, texts):
        """
        文本向量化
        
        Args:
            texts: 文本列表
            
        Returns:
            向量矩阵 (n_samples, embedding_dim)
        """
        logger.info(f"开始向量化 {len(texts)} 条文本...")
        
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True  # 归一化
            )
            
            logger.info(f"向量化完成！形状: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"向量化失败: {e}")
            raise


class BERTopicClusterer:
    """第三阶段：BERTopic 话题聚类（UMAP + HDBSCAN）"""
    
    def __init__(self,
                 min_cluster_size=10,
                 min_samples=5,
                 n_neighbors=15,
                 n_components=5):
        """
        初始化 BERTopic 聚类器
        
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
        
        logger.info("")
        logger.info("="*70)
        logger.info("第三阶段：BERTopic 话题聚类")
        logger.info("="*70)
        logger.info(f"UMAP 参数: n_neighbors={n_neighbors}, n_components={n_components}")
        logger.info(f"HDBSCAN 参数: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
        
        self._create_model()
    
    def _create_model(self):
        """创建 BERTopic 模型（按照开发文档配置）"""
        try:
            from bertopic import BERTopic
            from umap import UMAP
            from hdbscan import HDBSCAN
            from sklearn.feature_extraction.text import CountVectorizer
            
            logger.info("构建 BERTopic 管道...")
            
            # 1. UMAP 降维
            umap_model = UMAP(
                n_neighbors=self.n_neighbors,
                n_components=self.n_components,
                metric='cosine',
                min_dist=0.0,
                random_state=42
            )
            logger.info("✓ UMAP 降维器已配置")
            
            # 2. HDBSCAN 聚类（严谨模式：宁缺毋滥）
            hdbscan_model = HDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=self.min_samples,
                metric='euclidean',  # 兼容旧版hdbscan/sklearn，避免cosine报错
                cluster_selection_method='eom',
                prediction_data=True,
                cluster_selection_epsilon=0.3  # 增加这个参数，提高聚类严谨性
            )
            logger.info("✓ HDBSCAN 聚类器已配置（严谨模式：只聚类高相似度样本）")
            
            # 3. CountVectorizer（用于c-TF-IDF）
            # 定义停用词（英文+常见无意义词）
            stop_words_list = [
                'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                'should', 'could', 'may', 'might', 'can', 'must',
                'a', 'an', 'and', 'or', 'but', 'if', 'when', 'where', 'why', 'how',
                'from', 'to', 'in', 'on', 'at', 'by', 'for', 'with', 'as', 'of',
                'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them',
                'we', 'our', 'you', 'your', 'he', 'she', 'his', 'her',
                'which', 'who', 'what', 'there', 'here',
                'then', 'than', 'so', 'such', 'only', 'also', 'any', 'some',
                'all', 'each', 'every', 'both', 'few', 'more', 'most',
                'other', 'another', 'much', 'many',
                'fig', 'figure', 'table', 'equation', 'section', 'chapter',
                '21', '22', '23', '24', '25'  # 常见数字
            ]
            
            vectorizer_model = CountVectorizer(
                max_features=1500,
                ngram_range=(1, 2),
                stop_words=stop_words_list,  # 过滤停用词
                min_df=3,  # 降低到3次，提取更多特征
                token_pattern=r'\b[a-zA-Z]{3,}\b'  # 降低到3个字母
            )
            logger.info("✓ c-TF-IDF 向量化器已配置（含停用词过滤）")
            
            # 创建 BERTopic
            self.topic_model = BERTopic(
                umap_model=umap_model,
                hdbscan_model=hdbscan_model,
                vectorizer_model=vectorizer_model,
                top_n_words=10,
                verbose=True,
                calculate_probabilities=False
            )
            
            logger.info("BERTopic 管道构建成功！")
            
        except Exception as e:
            logger.error(f"构建 BERTopic 失败: {e}")
            raise
    
    def fit_transform(self, texts, embeddings):
        """
        训练并聚类
        
        Args:
            texts: 文本列表
            embeddings: 预计算的向量
            
        Returns:
            topics: 话题标签
            probs: 话题概率
        """
        logger.info(f"开始聚类 {len(texts)} 条文本...")
        
        try:
            topics, probs = self.topic_model.fit_transform(texts, embeddings)
            
            unique_topics = set(topics)
            logger.info(f"聚类完成！发现 {len(unique_topics)} 个话题")
            
            # 统计
            import pandas as pd
            topic_counts = pd.Series(topics).value_counts()
            outliers = (pd.Series(topics) == -1).sum()
            
            logger.info(f"离群点数量: {outliers}")
            logger.info(f"最大话题包含: {topic_counts.max()} 条文本")
            
            return topics, probs
            
        except Exception as e:
            logger.error(f"聚类失败: {e}")
            raise
    
    def get_topic_info(self):
        """获取话题信息"""
        return self.topic_model.get_topic_info()


def main():
    """主流程 - 严格按照开发文档执行"""
    
    logger.info("="*70)
    logger.info("翻译数据分析系统 - 完整流程")
    logger.info("严格按照开发文档要求实现")
    logger.info("="*70)
    logger.info("")
    
    # ========== 数据加载 ==========
    csv_path = r"C:\Users\admin\Downloads\翻译.csv"
    column_name = 'ai_request_content'
    
    logger.info("加载数据...")
    logger.info(f"文件: {csv_path}")
    
    if not Path(csv_path).exists():
        logger.error(f"文件不存在: {csv_path}")
        sys.exit(1)
    
    # 读取CSV
    for encoding in ['utf-8', 'gbk', 'gb2312']:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            df.columns = df.columns.str.strip()
            logger.info(f"成功加载（编码: {encoding}）")
            break
        except:
            continue
    
    if column_name not in df.columns:
        logger.error(f"列 '{column_name}' 不存在")
        logger.info(f"可用列: {list(df.columns)}")
        sys.exit(1)
    
    texts = df[column_name].fillna('').astype(str).tolist()
    original_total = len(texts)  # 记录原始数据量
    logger.info(f"原始数据: {original_total:,} 条")
    
    # 预处理：严格的质量过滤
    MIN_LENGTH = 15  # 提高到15个字符
    MAX_LENGTH = 3000
    
    def is_high_quality_text(text):
        """
        严格的文本质量判断
        只保留高质量、完整的文本用于分析
        """
        # 1. 基础长度检查
        if len(text) < MIN_LENGTH or len(text) > MAX_LENGTH:
            return False
        
        # 2. 过滤纯数字、纯符号
        if text.replace(' ', '').replace(',', '').replace('.', '').replace('-', '').isdigit():
            return False
        
        # 3. 计算有效字符占比（字母+汉字+日韩文）
        valid_chars = sum(
            c.isalpha() or 
            '\u4e00' <= c <= '\u9fff' or  # 中文
            '\u3040' <= c <= '\u30ff' or  # 日文假名
            '\uac00' <= c <= '\ud7af'     # 韩文
            for c in text
        )
        
        # 有效字符必须占50%以上
        if valid_chars / len(text) < 0.5:
            return False
        
        # 4. 过滤过多重复字符（如"......."）
        if any(c * 5 in text for c in ['.', ',', '-', '_', ' ']):
            return False
        
        # 5. 至少包含3个单词（用空格分割）
        words = text.split()
        if len(words) < 3:
            return False
        
        # 6. 过滤疑似表格、代码、公式
        suspicious_patterns = [
            text.count('|') > 3,  # 表格
            text.count('\t') > 3,  # 制表符过多
            text.count('=') > 5,  # 公式或代码
            text.count(';') > 5,  # 代码
            text.startswith('http'),  # URL
            text.count('©') > 0,  # 版权符号
            text.count('®') > 0,  # 商标符号
        ]
        if any(suspicious_patterns):
            return False
        
        return True
    
    texts_filtered = []
    original_count = len(texts)
    
    for t in texts:
        t_clean = t.strip()
        if t_clean and is_high_quality_text(t_clean):
            texts_filtered.append(t_clean)
    
    texts = texts_filtered
    filtered_count = original_count - len(texts)
    logger.info(f"预处理后（严格质量过滤）:")
    logger.info(f"  原始数据: {original_count:,} 条")
    logger.info(f"  过滤掉: {filtered_count:,} 条 ({filtered_count/original_count*100:.1f}%)")
    logger.info(f"  保留高质量数据: {len(texts):,} 条")
    logger.info("")
    
    # ========== 第一阶段：GlotLID 语言识别 ==========
    detector = GlotLIDDetector(
        model_name="/kas-model/100911/107516",  # 本地GlotLID模型路径
        confidence_threshold=0.6
    )
    
    lang_results = detector.detect(texts, batch_size=32)
    
    # ========== 数据质量二次过滤：移除低置信度的语言识别结果 ==========
    logger.info("")
    logger.info("="*70)
    logger.info("数据质量二次过滤：移除语言识别不确定的文本")
    logger.info("="*70)
    
    # 过滤前统计
    before_filter = len(texts)
    filtered_texts = []
    filtered_languages = []
    filtered_confidences = []
    
    for text, (lang, score) in zip(texts, lang_results):
        # 只保留成功识别且置信度高的
        if not lang.startswith("FILTERED_"):
            filtered_texts.append(text)
            filtered_languages.append(lang)
            filtered_confidences.append(score)
    
    # 统计过滤信息
    filtered_out = before_filter - len(filtered_texts)
    logger.info(f"  语言识别前: {before_filter:,} 条")
    logger.info(f"  过滤掉低置信度: {filtered_out:,} 条 ({filtered_out/before_filter*100:.1f}%)")
    logger.info(f"  保留高置信度: {len(filtered_texts):,} 条")
    
    # 更新数据
    texts = filtered_texts
    languages = filtered_languages
    confidences = filtered_confidences
    
    logger.info("")
    logger.info("最终用于分析的语言分布（Top 10）:")
    from collections import Counter
    lang_dist = Counter(languages)
    for lang, count in lang_dist.most_common(10):
        pct = count / len(languages) * 100
        logger.info(f"  {lang:20} {count:8,} ({pct:5.1f}%)")
    
    # ========== 第二阶段：BGE-M3 向量化 ==========
    embedder = BGEM3Embedder(
        model_name="/kas-model/100879/107320",  # 本地BGE-M3模型路径
        batch_size=128  # 优化：增大批次（内存不高可以增大，提速2-3倍）
    )
    
    embeddings = embedder.encode(texts)
    
    # ========== 第三阶段：BERTopic 聚类（严谨模式）==========
    logger.info("")
    logger.info("="*70)
    logger.info("聚类策略：宁缺毋滥")
    logger.info("说明：只对高度相似的文本聚类，不强求所有文本都归类")
    logger.info("      接受较高的离群点比例（-1），确保聚类质量")
    logger.info("="*70)
    
    clusterer = BERTopicClusterer(
        min_cluster_size=15,  # 提高到15，要求更多样本才能成簇
        min_samples=8,        # 提高到8，要求更多邻居才能成为核心点
        n_neighbors=20,       # 提高邻居数
        n_components=5
    )
    
    topics, probs = clusterer.fit_transform(texts, embeddings)
    
    # 统计聚类结果
    from collections import Counter
    topic_dist = Counter(topics)
    n_clusters = len([t for t in topic_dist.keys() if t != -1])
    n_outliers = topic_dist.get(-1, 0)
    
    logger.info("")
    logger.info(f"聚类结果统计:")
    logger.info(f"  发现有效聚类: {n_clusters} 个")
    logger.info(f"  离群点（未归类）: {n_outliers:,} 条 ({n_outliers/len(topics)*100:.1f}%)")
    logger.info(f"  已归类文本: {len(topics)-n_outliers:,} 条 ({(len(topics)-n_outliers)/len(topics)*100:.1f}%)")
    logger.info("")
    logger.info("注：离群点比例较高是正常的，这确保了聚类的高质量")
    
    # ========== 保存结果 ==========
    logger.info("")
    logger.info("="*70)
    logger.info("保存结果和统计分析")
    logger.info("="*70)
    
    output_dir = Path('output')
    output_dir.mkdir(exist_ok=True)
    
    # 完整结果
    result_df = pd.DataFrame({
        'text': texts,
        'language': languages,
        'language_confidence': confidences,
        'topic': topics  # BERTopic话题ID（即领域/场景）
    })
    
    result_file = output_dir / 'full_pipeline_result.csv'
    result_df.to_csv(result_file, index=False, encoding='utf-8-sig')
    logger.info(f"完整结果: {result_file}")
    
    # ========== 核心统计：语言占比 ==========
    logger.info("\n" + "="*70)
    logger.info("统计分析：语言占比")
    logger.info("="*70)
    
    lang_stats = result_df['language'].value_counts()
    lang_pct = result_df['language'].value_counts(normalize=True) * 100
    
    lang_summary = pd.DataFrame({
        'language': lang_stats.index,
        'count': lang_stats.values,
        'percentage': lang_pct.values
    })
    
    # 保存语言统计
    lang_file = output_dir / '1_语言占比.csv'
    lang_summary.to_csv(lang_file, index=False, encoding='utf-8-sig')
    logger.info(f"\n✓ 已保存: {lang_file}")
    
    # 打印Top 10
    logger.info("\n语言分布（Top 10）:")
    for idx, row in lang_summary.head(10).iterrows():
        logger.info(f"  {row['language']:20} {row['count']:8,} 条  ({row['percentage']:6.2f}%)")
    
    # ========== 核心统计：每个语言下的话题（领域）占比 ==========
    logger.info("\n" + "="*70)
    logger.info("统计分析：每个语言下的话题（领域）分布")
    logger.info("="*70)
    logger.info("注：BERTopic的topic就是自动发现的领域/场景")
    logger.info("")
    
    # 获取话题关键词
    topic_info = clusterer.get_topic_info()
    topic_keywords = {}
    for _, row in topic_info.iterrows():
        topic_id = row['Topic']
        # 提取前5个关键词
        keywords = clusterer.topic_model.get_topic(topic_id)
        if keywords:
            keyword_str = ', '.join([word for word, _ in keywords[:5]])
            topic_keywords[topic_id] = keyword_str
        else:
            topic_keywords[topic_id] = ''
    
    lang_topic_stats = []
    
    # 对每种语言分析其话题分布
    for lang in lang_summary.head(10)['language']:  # Top 10语言
        lang_data = result_df[result_df['language'] == lang]
        topic_dist = lang_data['topic'].value_counts()
        topic_pct = lang_data['topic'].value_counts(normalize=True) * 100
        
        logger.info(f"\n{lang}（共{len(lang_data):,}条）:")
        logger.info(f"{'话题ID':<10} {'数量':<10} {'占比':<10} {'关键词'}")
        logger.info("-" * 70)
        
        for topic_id in topic_dist.head(10).index:
            count = topic_dist[topic_id]
            pct = topic_pct[topic_id]
            keywords = topic_keywords.get(topic_id, '')
            
            if topic_id == -1:
                logger.info(f"  {topic_id:<10} {count:<10,} {pct:>5.1f}%     (离群点)")
            else:
                logger.info(f"  {topic_id:<10} {count:<10,} {pct:>5.1f}%     {keywords}")
            
            # 记录到统计表
            lang_topic_stats.append({
                'language': lang,
                'topic_id': topic_id,
                'topic_keywords': keywords,
                'count': count,
                'percentage': pct
            })
    
    # 保存语言×话题统计
    lang_topic_df = pd.DataFrame(lang_topic_stats)
    lang_topic_file = output_dir / '2_语言_话题占比.csv'
    lang_topic_df.to_csv(lang_topic_file, index=False, encoding='utf-8-sig')
    logger.info(f"\n✓ 已保存: {lang_topic_file}")
    
    # ========== 测试集抽取（按语言与领域分布） ==========
    logger.info("\n" + "="*70)
    logger.info("测试集抽取：非英语按语言，英语取高质量Top")
    logger.info("="*70)

    def add_quality_score(df):
        """质量评分：语言置信度 + 文本长度"""
        df = df.copy()
        text_len = df['text'].str.len().clip(lower=1)
        length_score = text_len / text_len.max()
        df['quality_score'] = df['language_confidence'] * 0.7 + length_score * 0.3
        return df

    scored_df = add_quality_score(result_df)

    # 质量阈值（过滤质量过差样本）
    min_confidence = 0.95
    min_text_len = 20

    # 1) 非英语：每种语言最多抽取20条高质量样本
    non_eng_df = scored_df[
        (scored_df['language'] != 'eng_Latn') &
        (scored_df['language_confidence'] >= min_confidence) &
        (scored_df['text'].str.len() >= min_text_len)
    ]
    non_eng_samples = []
    non_eng_per_lang = 20  # 每种语言最多20条

    for lang in non_eng_df['language'].unique():
        lang_df = non_eng_df[non_eng_df['language'] == lang]
        top_n = min(non_eng_per_lang, len(lang_df))
        selected = lang_df.sort_values('quality_score', ascending=False).head(top_n)
        non_eng_samples.append(selected)
        logger.info(f"  非英语 {lang}: 抽取 {top_n} 条")

    non_eng_result = pd.concat(non_eng_samples, ignore_index=True) if non_eng_samples else pd.DataFrame()
    non_eng_file = output_dir / '5_非英语测试集.csv'
    non_eng_result.to_csv(non_eng_file, index=False, encoding='utf-8-sig')
    logger.info(f"\n✓ 已保存: {non_eng_file}")

    # 2) 英语：只取最好的300条（不过多）
    eng_df = scored_df[
        (scored_df['language'] == 'eng_Latn') &
        (scored_df['language_confidence'] >= min_confidence) &
        (scored_df['text'].str.len() >= min_text_len)
    ]
    eng_top_n = min(300, len(eng_df))
    eng_result = eng_df.sort_values('quality_score', ascending=False).head(eng_top_n)
    eng_file = output_dir / '6_英语高质量Top300.csv'
    eng_result.to_csv(eng_file, index=False, encoding='utf-8-sig')
    logger.info(f"✓ 已保存: {eng_file}")

    # 3) 合并测试集
    combined_result = pd.concat([eng_result, non_eng_result], ignore_index=True)
    combined_file = output_dir / '7_综合测试集.csv'
    combined_result.to_csv(combined_file, index=False, encoding='utf-8-sig')
    logger.info(f"✓ 已保存: {combined_file}")

    # BERTopic完整话题信息
    topic_file = output_dir / '3_所有话题关键词.csv'
    topic_info.to_csv(topic_file, index=False, encoding='utf-8-sig')
    logger.info(f"✓ 已保存: {topic_file}")
    
    logger.info("\n" + "="*70)
    logger.info("分析完成！")
    logger.info("="*70)
    logger.info("")
    logger.info("📊 数据过滤漏斗统计：")
    logger.info(f"  ① 原始数据:              {original_total:>10,} 条  (100.0%)")
    
    # 计算各阶段数据量
    after_quality_filter = before_filter  # 质量过滤后
    after_lang_filter = len(texts)  # 语言过滤后
    n_outliers_final = topic_dist.get(-1, 0)
    n_clustered = len(topics) - n_outliers_final
    
    logger.info(f"  ② 质量过滤后:            {after_quality_filter:>10,} 条  ({after_quality_filter/original_total*100:>5.1f}%)")
    logger.info(f"     └─ 过滤: 长度不足、格式异常、低质量文本")
    logger.info(f"  ③ 语言识别后:            {after_lang_filter:>10,} 条  ({after_lang_filter/original_total*100:>5.1f}%)")
    logger.info(f"     └─ 过滤: 语言识别置信度不足")
    logger.info(f"  ④ 成功聚类（归类）:      {n_clustered:>10,} 条  ({n_clustered/original_total*100:>5.1f}%)")
    logger.info(f"  ⑤ 离群点（未归类）:      {n_outliers_final:>10,} 条  ({n_outliers_final/original_total*100:>5.1f}%)")
    logger.info("")
    logger.info(f"最终分析结果:")
    logger.info(f"  - 识别语言数: {len(set(languages))} 种")
    logger.info(f"  - 发现有效话题数: {len(set(topics)) - (1 if -1 in topics else 0)} 个")
    logger.info(f"  - 高质量聚类占比: {n_clustered/after_lang_filter*100:.1f}% （在通过语言识别的数据中）")
    
    # ========== 保存离群点样本（用于质量检查）==========
    outlier_mask = result_df['topic'] == -1
    outlier_df = result_df[outlier_mask].head(200)  # 保存前200个离群点样本
    outlier_file = output_dir / '4_离群点样本.csv'
    outlier_df.to_csv(outlier_file, index=False, encoding='utf-8-sig')
    logger.info(f"✓ 已保存: {outlier_file} (前200个离群点样本)")
    
    logger.info("")
    logger.info("="*70)
    logger.info("📊 核心输出文件（按顺序查看）")
    logger.info("="*70)
    logger.info(f"  1. 1_语言占比.csv           - 每种语言的数量和占比")
    logger.info(f"  2. 2_语言_话题占比.csv      - 每种语言下各话题的占比和关键词")
    logger.info(f"  3. 3_所有话题关键词.csv     - BERTopic提取的所有话题详情")
    logger.info(f"  4. 4_离群点样本.csv         - 未归类的样本（用于质量检查）")
    logger.info(f"  5. full_pipeline_result.csv - 完整数据（含所有结果）")
    logger.info("")
    logger.info("💡 说明：")
    logger.info("  - 离群点（topic=-1）是正常的，表示这些文本与任何聚类都不够相似")
    logger.info("  - 严谨的聚类标准确保了聚类结果的高质量和可解释性")
    logger.info("  - 只有真正相似的文本才会被归为同一类")
    logger.info("")


if __name__ == '__main__':
    main()
