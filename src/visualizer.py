import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src import config

# 设置绘图风格 (解决中文乱码问题需视系统而定，这里使用英文标签以保证兼容性)
sns.set(style="whitegrid")

def plot_eda(df, save_prefix="eda"):
    """
    对训练数据进行探索性数据分析并保存图表。
    """
    print("正在生成 EDA 图表...")
    
    # 1. 存活率与性别的关系 (柱状图)
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Sex', y='Survived', data=df, palette='viridis')
    plt.title('Survival Rate by Sex')
    plt.savefig(config.FIGURES_DIR / f"{save_prefix}_survival_by_sex.png")
    plt.close()

    # 2. 存活率与舱位等级的关系 (柱状图)
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Pclass', y='Survived', data=df, palette='magma')
    plt.title('Survival Rate by Pclass')
    plt.savefig(config.FIGURES_DIR / f"{save_prefix}_survival_by_pclass.png")
    plt.close()

    # 3. 年龄分布 (直方图 + KDE)
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='Age', hue='Survived', kde=True, element="step", palette='coolwarm')
    plt.title('Age Distribution by Survival')
    plt.savefig(config.FIGURES_DIR / f"{save_prefix}_age_distribution.png")
    plt.close()

    # 4. 票价分布 (直方图) - 处理偏度
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Fare'], kde=True, color='purple')
    plt.title('Fare Distribution')
    plt.savefig(config.FIGURES_DIR / f"{save_prefix}_fare_distribution.png")
    plt.close()

    # 5. 特征相关性热力图 (仅计算数值列)
    plt.figure(figsize=(12, 10))
    # 选择数值类型的列
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Matrix')
    plt.savefig(config.FIGURES_DIR / f"{save_prefix}_correlation_heatmap.png")
    plt.close()

    print(f"EDA 图表已保存至: {config.FIGURES_DIR}")