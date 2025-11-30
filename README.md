# Titanic Survival Prediction (泰坦尼克号生存率分析)
kaggle项目 https://www.kaggle.com/competitions/titanic
基于 Python 的二分类机器学习项目，旨在通过泰坦尼克号乘客数据预测生存情况。
项目采用模块化架构设计，涵盖数据清洗、特征工程、多模型对比及可视化分析。

## 📁 项目结构

```text
titanic_prediction/
├── data/
│   ├── raw/                  # 原始数据集 
│   │   ├──train.csv          # 训练集
│   │   ├──test.csv           # 测试集
│   │   └──genfer_submission.csv #kaggle提交案例
│   └── processed/            # 预处理后的中间数据
├── notebooks/                # Jupyter Notebooks 实验区
│   ├── 1.0_EDA_and_Visualization.ipynb       # 探索性数据分析
│   ├── 2.0_Preprocessing_and_Features.ipynb  # 特征工程逻辑验证
│   └── 3.0_Model_Training_and_Evaluation.ipynb # 模型训练与评估
├── src/                      # 核心源码
│   ├── config.py             # 配置管理
│   ├── data_loader.py        # 数据加载
│   ├── preprocessor.py       # 数据预处理管道
│   ├── feature_eng.py        # 特征提取
│   ├── models.py             # 模型训练与评估
│   └── visualizer.py         # 可视化工具
├── models/                   # 训练好的模型 (.pkl)
├── reports/                  # 报告与图表
│   ├── figures/              # 输出图片
│   └──report_cn.md           # 中文报告
├── requirements.txt          # 依赖清单
└── README.md
```

# 🚀 快速开始
1) 克隆仓库
```bash
git clone https://github.com/yourusername/titanic_prediction.git
cd titanic_prediction
```
2) 安装依赖
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
3) 运行实验
 按照顺序运行 `notebooks/` 目录下的 Jupyter Notebook 即可重现实验结果。
# 📊 实验结果摘要
* 最佳模型: Random Forest 和 SVM
* 准确率 (Accuracy): ~82%
* 关键特征: Sex, Title, Fare, Pclass