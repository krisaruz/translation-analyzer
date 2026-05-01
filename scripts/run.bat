@echo off
chcp 65001 >nul
echo ========================================
echo 翻译数据分析系统
echo ========================================
echo.

..\translation_env\Scripts\python.exe ..\main.py

pause
