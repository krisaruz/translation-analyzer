# -*- coding: utf-8 -*-
"""可视化模块 - 生成各种统计图表"""

import logging
import pandas as pd
import numpy as np
from typing import List
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class DataVisualizer:
    """数据可视化器"""
    
    def __init__(self, output_dir: str = 'output'):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        logger.info(f"可视化输出目录: {self.output_dir}")
    
    def plot_language_distribution(self, lang_dist: pd.DataFrame, top_n: int = 20):
        """
        绘制语言分布图
        
        Args:
            lang_dist: 语言分布数据框
            top_n: 显示前 N 种语言
        """
        logger.info(f"绘制语言分布图 (Top {top_n})...")
        
        # 取前 N 种语言
        data = lang_dist.head(top_n)
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. 柱状图
        colors = sns.color_palette("husl", len(data))
        ax1.barh(data['language'], data['count'], color=colors)
        ax1.set_xlabel('数量', fontsize=12)
        ax1.set_ylabel('语言', fontsize=12)
        ax1.set_title(f'语言分布 - Top {top_n}', fontsize=14, fontweight='bold')
        ax1.invert_yaxis()
        
        # 添加数值标签
        for i, (count, pct) in enumerate(zip(data['count'], data['percentage'])):
            ax1.text(count, i, f' {count} ({pct:.1f}%)', va='center', fontsize=9)
        
        # 2. 饼图
        ax2.pie(data['count'], labels=data['language'], autopct='%1.1f%%', 
                colors=colors, startangle=90)
        ax2.set_title(f'语言占比 - Top {top_n}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存
        output_path = self.output_dir / 'language_distribution.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"语言分布图已保存: {output_path}")
        plt.close()
    
    def plot_topic_distribution(self, topic_info: pd.DataFrame, top_n: int = 15):
        """
        绘制话题分布图
        
        Args:
            topic_info: 话题信息数据框
            top_n: 显示前 N 个话题
        """
        logger.info(f"绘制话题分布图 (Top {top_n})...")
        
        # 过滤离群点，取前 N 个话题
        data = topic_info[topic_info['Topic'] != -1].head(top_n)
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 柱状图
        colors = sns.color_palette("coolwarm", len(data))
        bars = ax.barh(range(len(data)), data['Count'], color=colors)
        
        # 设置 Y 轴标签（话题 ID + 关键词）
        labels = [f"话题 {row['Topic']}" for _, row in data.iterrows()]
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels(labels, fontsize=10)
        
        ax.set_xlabel('文档数量', fontsize=12)
        ax.set_ylabel('话题', fontsize=12)
        ax.set_title(f'话题分布 - Top {top_n}', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # 添加数值标签
        for i, (bar, count) in enumerate(zip(bars, data['Count'])):
            ax.text(count, i, f' {count}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        # 保存
        output_path = self.output_dir / 'topic_distribution.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"话题分布图已保存: {output_path}")
        plt.close()
    
    def plot_language_topic_heatmap(self, lang_topic_dist: pd.DataFrame, 
                                   top_languages: int = 10, top_topics: int = 10):
        """
        绘制语言-话题热力图
        
        Args:
            lang_topic_dist: 语言-话题分布数据框
            top_languages: 显示前 N 种语言
            top_topics: 显示前 N 个话题
        """
        logger.info("绘制语言-话题热力图...")
        
        # 透视表
        pivot = lang_topic_dist.pivot_table(
            index='language', 
            columns='topic', 
            values='count', 
            fill_value=0
        )
        
        # 过滤离群点
        if -1 in pivot.columns:
            pivot = pivot.drop(columns=[-1])
        
        # 取前 N 种语言和话题
        top_langs = pivot.sum(axis=1).nlargest(top_languages).index
        top_tops = pivot.sum(axis=0).nlargest(top_topics).index
        
        pivot_filtered = pivot.loc[top_langs, top_tops]
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # 热力图
        sns.heatmap(
            pivot_filtered, 
            annot=True, 
            fmt='g', 
            cmap='YlOrRd',
            cbar_kws={'label': '文档数量'},
            linewidths=0.5,
            ax=ax
        )
        
        ax.set_xlabel('话题 ID', fontsize=12)
        ax.set_ylabel('语言', fontsize=12)
        ax.set_title(f'语言-话题分布热力图 (Top {top_languages} 语言 × Top {top_topics} 话题)', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存
        output_path = self.output_dir / 'language_topic_heatmap.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"热力图已保存: {output_path}")
        plt.close()
    
    def plot_confidence_distribution(self, lang_dist: pd.DataFrame):
        """
        绘制置信度分布图
        
        Args:
            lang_dist: 语言分布数据框
        """
        logger.info("绘制置信度分布图...")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 柱状图
        colors = ['red' if conf < 0.6 else 'green' for conf in lang_dist['avg_confidence']]
        ax.barh(lang_dist['language'].head(20), lang_dist['avg_confidence'].head(20), 
                color=colors, alpha=0.7)
        
        # 添加阈值线
        ax.axvline(x=0.6, color='blue', linestyle='--', linewidth=2, label='置信度阈值 (0.6)')
        
        ax.set_xlabel('平均置信度', fontsize=12)
        ax.set_ylabel('语言', fontsize=12)
        ax.set_title('语言识别置信度分布', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.legend()
        
        plt.tight_layout()
        
        # 保存
        output_path = self.output_dir / 'confidence_distribution.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"置信度分布图已保存: {output_path}")
        plt.close()
    
    def generate_all_plots(self, lang_dist: pd.DataFrame, topic_info: pd.DataFrame,
                          lang_topic_dist: pd.DataFrame):
        """
        生成所有可视化图表
        
        Args:
            lang_dist: 语言分布数据框
            topic_info: 话题信息数据框
            lang_topic_dist: 语言-话题分布数据框
        """
        logger.info("="*60)
        logger.info("生成可视化图表")
        logger.info("="*60)
        
        try:
            self.plot_language_distribution(lang_dist)
            self.plot_topic_distribution(topic_info)
            self.plot_language_topic_heatmap(lang_topic_dist)
            self.plot_confidence_distribution(lang_dist)
            
            logger.info("所有可视化图表生成完成！")
            
        except Exception as e:
            logger.error(f"生成图表失败: {e}")
