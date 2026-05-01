# 翻译数据分析系统

## 需求背景

对翻译业务的20万条数据进行分析，实现：
1. **语言识别**：识别每种语言及其占比
2. **场景聚类**：每种语言下不同领域/场景的占比

## 技术方案（按开发文档）

### 第一阶段：GlotLID v3.0 语言识别
- **模型**：GlotLID（FastText格式，支持2000+语言）
- **置信度阈值**：0.6（低于0.6标记为Ambiguous）
- **三层优化策略**：
  1. 停用词预过滤（快速识别英/法/西/德）
  2. 闭集约束（只在10种主要语言中选择）
  3. 阈值阻断（高资源语言要求0.85+置信度）

### 第二阶段：BGE-M3 文本向量化
- **模型**：BAAI/bge-m3（多语言统一向量空间）
- **向量维度**：1024
- **归一化**：L2归一化

### 第三阶段：BERTopic 话题聚类
- **UMAP降维**：15邻居，降至5维
- **HDBSCAN聚类**：最小聚类10，样本5
- **c-TF-IDF**：提取话题关键词（过滤停用词）

### 数据预处理（严格质量控制）
- **长度过滤**：15 ≤ 字符数 ≤ 3000
- **质量过滤**：
  - 有效字符（字母/汉字）占比 ≥ 50%
  - 至少包含3个单词
  - 过滤纯数字、纯符号、表格、代码片段
  - 过滤不完整文本（如"e worry abou"）
- **语言置信度过滤**：
  - 高资源语言（英/法/西/德）：置信度 ≥ 0.80
  - 其他语言：置信度 ≥ 0.70
  - 低置信度文本直接过滤，不标记为"Ambiguous"

### 聚类策略（宁缺毋滥）
- **原则**：只对高度相似的文本进行聚类，接受较高的离群点比例
- **HDBSCAN 参数**：
  - min_cluster_size = 15（要求更多样本才能成簇）
  - min_samples = 8（提高核心点要求）
  - metric = 'cosine'（余弦相似度，更适合文本）
- **离群点**：未归类的文本（topic=-1）是正常的，确保聚类质量

---

## 快速开始

### 环境配置
```bash
# 创建conda环境
conda create -n translation python=3.9 -y
conda activate translation

# 安装依赖
pip install -r requirements.txt

# 运行
python main.py
```

### 模型路径配置

编辑 `src/full_pipeline.py`：

```python
# 第63行 - GlotLID模型路径
local_repo_path = "/your/model/path"

# 第467行 - BGE-M3模型路径  
model_name = "/your/model/path"

# 第489行 - CSV数据路径
csv_path = r"/your/data/path.csv"
```

---

## 输出结果

### 核心文件（output目录）

**1. `1_语言占比.csv`**
- 每种语言的数量和占比
- 仅包含高置信度识别的语言（已过滤低质量数据）

**2. `2_语言_话题占比.csv`**
- 每种语言下各话题（领域/场景）的占比和关键词
- BERTopic自动发现的话题即为领域分类
- topic=-1 表示离群点（未归类文本）

**3. `3_所有话题关键词.csv`**
- BERTopic提取的所有话题详情

**4. `4_离群点样本.csv`**
- 未能归类的文本样本（前200条）
- 用于质量检查和了解哪些文本未被聚类

**5. `full_pipeline_result.csv`**
- 完整数据（含所有文本、语言、话题标签）

### 数据质量说明

- **高过滤率是正常的**：为了确保分析质量，低质量文本会被过滤
- **离群点比例较高是预期的**：严格的聚类标准确保只有真正相似的文本才会被归为一类
- **最终分析的都是高质量数据**：宁缺毋滥的原则确保结果可靠

---

## 性能优化

**批处理大小**（第551行）：
```python
batch_size=128  # 根据内存调整（128/256/512）
```

**GPU加速**（第312行，如果有GPU）：
```python
device='cuda'  # CPU改为cuda
```

**多核CPU**（第7-12行）：
```python
os.environ['OMP_NUM_THREADS'] = '16'  # 根据CPU核心数调整
```

---

## 依赖

见 `requirements.txt`

核心：transformers, torch, sentence-transformers, bertopic, umap-learn, hdbscan, fasttext-wheel

---

## Docker部署

```bash
docker build -t translation-analyzer .
docker-compose up
```
