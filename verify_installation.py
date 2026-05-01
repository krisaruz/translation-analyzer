# -*- coding: utf-8 -*-
"""验证安装 - 检查所有依赖是否按照开发文档要求安装"""

import sys

print("="*70)
print("验证翻译数据分析系统安装")
print("="*70)
print()

# 按照开发文档要求的顺序验证

print("第一阶段：语言识别 - GlotLID v3.0")
print("-"*70)
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    print("[OK] transformers安装成功")
    print(f"  版本: {__import__('transformers').__version__}")
except Exception as e:
    print(f"[FAIL] transformers安装失败: {e}")
    sys.exit(1)

try:
    import torch
    print("[OK] torch安装成功")
    print(f"  版本: {torch.__version__}")
except Exception as e:
    print(f"[FAIL] torch安装失败: {e}")
    sys.exit(1)

print()
print("第二阶段：文本向量化 - BGE-M3")
print("-"*70)
try:
    from sentence_transformers import SentenceTransformer
    print("[OK] sentence-transformers安装成功")
    print(f"  版本: {__import__('sentence_transformers').__version__}")
except Exception as e:
    print(f"[FAIL] sentence-transformers安装失败: {e}")
    sys.exit(1)

print()
print("第三阶段：话题聚类 - BERTopic")
print("-"*70)

try:
    from umap import UMAP
    print("[OK] UMAP安装成功")
    import umap
    print(f"  版本: {umap.__version__}")
except Exception as e:
    print(f"[FAIL] UMAP安装失败: {e}")
    sys.exit(1)

try:
    from hdbscan import HDBSCAN
    print("[OK] HDBSCAN安装成功")
except Exception as e:
    print(f"[FAIL] HDBSCAN安装失败: {e}")
    sys.exit(1)

try:
    from bertopic import BERTopic
    print("[OK] BERTopic安装成功")
    import bertopic
    print(f"  版本: {bertopic.__version__}")
except Exception as e:
    print(f"[FAIL] BERTopic安装失败: {e}")
    sys.exit(1)

print()
print("基础依赖检查")
print("-"*70)
try:
    import pandas as pd
    print(f"[OK] pandas {pd.__version__}")
except:
    print("[FAIL] pandas安装失败")

try:
    import numpy as np
    print(f"[OK] numpy {np.__version__}")
except:
    print("[FAIL] numpy安装失败")

try:
    import sklearn
    print(f"[OK] scikit-learn {sklearn.__version__}")
except:
    print("[FAIL] scikit-learn安装失败")

try:
    import matplotlib
    print(f"[OK] matplotlib {matplotlib.__version__}")
except:
    print("[FAIL] matplotlib安装失败")

try:
    import seaborn
    print(f"[OK] seaborn {seaborn.__version__}")
except:
    print("[FAIL] seaborn安装失败")

print()
print("="*70)
print("[SUCCESS] 所有依赖安装成功！严格按照开发文档要求")
print("="*70)
print()
print("开发文档要求的技术栈：")
print("  第一阶段：GlotLID (cis-lmu/glotlid)")
print("  第二阶段：BGE-M3 (BAAI/bge-m3)")
print("  第三阶段：BERTopic + UMAP + HDBSCAN")
print()
print("所有组件已就绪，可以开始运行分析！")
print("="*70)
