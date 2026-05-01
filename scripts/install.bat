@echo off
chcp 65001
echo ========================================
echo 翻译数据分析系统 - 环境安装
echo ========================================
echo.

echo [1/3] 创建虚拟环境...
python -m venv venv
if errorlevel 1 (
    echo 创建虚拟环境失败，请检查 Python 是否正确安装
    pause
    exit /b 1
)

echo.
echo [2/3] 激活虚拟环境...
call venv\Scripts\activate.bat

echo.
echo [3/3] 安装依赖包...
echo 这可能需要几分钟时间，首次运行会下载模型文件...
python -m pip install --upgrade pip
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo 安装过程中出现错误！
    echo 请检查网络连接或尝试使用国内镜像源:
    echo pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    pause
    exit /b 1
)

echo.
echo ========================================
echo 安装完成！
echo ========================================
echo.
echo 使用方法:
echo 1. 激活环境: venv\Scripts\activate.bat
echo 2. 运行程序: python main.py
echo 3. 退出环境: deactivate
echo.
pause
