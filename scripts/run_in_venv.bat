@echo off
chcp 65001
echo ========================================
echo 翻译数据分析系统 - 使用虚拟环境运行
echo ========================================
echo.
echo 虚拟环境: translation_env
echo 严格按照开发文档要求构建：
echo   - 第一阶段：GlotLID (cis-lmu/glotlid)
echo   - 第二阶段：BGE-M3 (BAAI/bge-m3)  
echo   - 第三阶段：BERTopic + UMAP + HDBSCAN
echo.
echo ========================================
echo.

translation_env\Scripts\python.exe advanced_analysis.py

pause
