# 泰坦尼克号生存率预测数据分析及可视化报告

## 1. 项目概述
本项目基于 Kaggle 经典的泰坦尼克号数据集，旨在构建机器学习模型以预测乘客的生存情况（二分类问题）。项目的核心目标不仅在于追求高预测准确率，更在于**对比不同机器学习算法**（回归、线性判别、树模型、支持向量机、近邻法）在同一特征集下的性能差异，从而评估模型的泛化能力和适用性。
原题kaggle项目 https://www.kaggle.com/competitions/titanic
项目仓库https://github.com/yanxiaolin0401/titanic_prediction.git

## 2. 数据集描述与预处理

原始训练集包含 891 条记录，测试集包含 418 条记录。为了提升模型表现，我们执行了严格的数据预处理管道：

### 2.1 数据清洗
*   **缺失值处理**：
    *   `Age`：使用中位数填充。
    *   `Fare`：使用中位数填充。
    *   `Embarked`：使用众数填充。
*   **特征剔除**：删除了 `PassengerId`, `Name`, `Ticket`, `Cabin` 等非结构化或高缺失特征。

### 2.2 特征工程 (Feature Engineering)
我们构造了新的特征以挖掘潜在信息，最终使用的 10 个特征为：
`['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Title', 'FamilySize', 'IsAlone']`

*   **Title (称谓)**：从姓名中提取了 `Mr`, `Miss`, `Mrs`, `Master` 等称谓，并进行了数值映射。
*   **FamilySize (家庭大小)**：计算公式为 `SibSp + Parch + 1`。
*   **IsAlone (是否独身)**：基于家庭大小生成的二元特征。

### 2.3 数据转换
*   **数值编码**：`Sex` (Male:0, Female:1), `Embarked` (S:0, C:1, Q:2)。
*   **标准化 (Standardization)**：针对 **`Age`**, **`Fare`**, **`FamilySize`** 三个连续变量使用了 `StandardScaler` 进行标准化处理，这对 SVM 和 KNN 算法的性能至关重要。

**最终数据形状**：
*   训练集：(891, 10)
*   测试集：(418, 10)

## 3. 探索性数据分析 (EDA) 摘要

通过可视化分析，我们确认了以下关键模式：
*   **性别 (Sex)**：女性的幸存率显著高于男性，是预测力最强的特征。
*   **舱位 (Pclass)**：一等舱乘客的幸存几率远高于三等舱。
*   **年龄 (Age)**：儿童（尤其是 `Master` 称谓）的生存率较高。
*   **相关性**：`Fare` 与 `Pclass` 呈负相关，与 `Survived` 呈正相关。

<img src="figures/eda_nb_survival_by_sex.png" alt="alt text" width="250" style="max-width:100%;height:auto;" />
<img src="figures/eda_nb_survival_by_pclass.png" alt="alt text" width="250" style="max-width:100%;height:auto;" />
<img src="figures/eda_nb_fare_distribution.png" alt="alt text" width="250" style="max-width:100%;height:auto;" />
<img src="figures/eda_nb_age_distribution.png" alt="alt text" width="250" style="max-width:100%;height:auto;" />

## 4. 机器学习模型构建与评估

本次实验采用了 **5折分层交叉验证 (Stratified 5-Fold CV)** 来评估模型性能，确保了结果的稳定性和可靠性。我们对比了六种不同机制的经典算法。

### 4.1 模型性能概览表
根据实验日志，各模型在交叉验证集上的平均表现如下：

| 模型 (Model)        | Accuracy   | Error Rate | Precision  | Recall     | F1 Score   | AUC        |
| :------------------ | :--------- | :--------- | :--------- | :--------- | :--------- | :--------- |
| **SVM**             | **0.8283** | **0.1717** | **0.8002** | 0.7366     | 0.7665     | 0.8559     |
| **Random Forest**   | 0.8260     | 0.1740     | 0.7830     | **0.7573** | **0.7696** | **0.8728** |
| Logistic Regression | 0.8115     | 0.1885     | 0.7643     | 0.7365     | 0.7487     | 0.8629     |
| LDA                 | 0.8103     | 0.1897     | 0.7634     | 0.7365     | 0.7478     | 0.8618     |
| KNN                 | 0.8080     | 0.1920     | 0.7723     | 0.7132     | 0.7391     | 0.8477     |
| Decision Tree       | 0.7957     | 0.2043     | 0.7274     | 0.7454     | 0.7357     | 0.7865     |

### 4.2 性能可视化
![模型性能对比](figures/model_comparison.png)

![ROC曲线](figures/roc_curves.png)

## 5. 算法对比分析 (深度讨论)

基于上述数据，我们对不同类型的算法进行了深入对比：

### 5.1 最佳表现：SVM vs. Random Forest
*   **准确率之王 (SVM)**：支持向量机 (SVM) 取得了最高的准确率 (**82.83%**)。这得益于我们在预处理阶段对数据进行了标准化，使得基于距离/边界的 SVM 能够很好地划分超平面。
*   **综合能力之王 (Random Forest)**：随机森林在 AUC (**0.8728**) 和 F1-Score (**0.7696**) 上表现最佳。AUC 最高说明随机森林在处理概率排序上最优，对正负样本的区分能力最强，且泛化能力通常优于 SVM。
*   **结论**：如果追求单一预测的准确性，SVM 略胜一筹；如果考虑到模型的稳健性和对各类别的平衡（F1值），随机森林是更好的选择。

### 5.2 线性模型 vs. 非线性模型
*   **线性模型 (Logistic Regression, LDA)**：表现非常稳定，准确率均在 **81%** 左右。这说明泰坦尼克号数据集包含大量线性可分的模式（如“女性”、“高票价”即幸存）。它们的 AUC 也很高 (>0.86)，证明了简单模型的鲁棒性。
*   **非线性模型**：SVM 和 Random Forest 通过捕捉特征间的非线性交互（例如：三等舱的女性 vs 一等舱的男性），将准确率提升了约 1.5-2 个百分点。

### 5.3 单一模型 vs. 集成模型
*   **Decision Tree (单一树)**：表现垫底 (**79.57%**)，且 AUC 最低。这印证了单棵决策树容易过拟合、泛化能力弱的特点。
*   **Random Forest (集成树)**：相比决策树，准确率提升了 **3%**，AUC 提升了近 **0.09**。通过 Bagging 策略，随机森林极大地降低了方差，证明了集成学习在表格数据上的统治力。

## 6. 结论与建议

### 6.1 实验结论
1.  **特征工程有效**：引入 `Title` 和 `FamilySize` 等特征后，所有模型的基准表现都较高（>80%），证明了特征挖掘的重要性。
2.  **标准化是关键**：对于 SVM 和 KNN，标准化的数据输入是其性能良好的基础。
3.  **模型选择**：
    *   **推荐模型**：**SVM** (用于最终提交，因 Accuracy 最高) 或 **Random Forest** (用于分析，因解释性好且 AUC 高)。
    *   **不推荐模型**：单棵决策树（Decision Tree），因其稳定性差。

### 6.2 提交策略
根据代码逻辑，我们自动选择了 **SVM** (Accuracy: 0.8283) 作为最佳模型，并在全量训练集上重新训练后，生成了提交文件 `submission.csv`。

### 6.3 未来工作方向
1.  **超参数调优**：对 SVM 的 `C`、`gamma` 和随机森林的 `n_estimators`、`max_depth` 进行 GridSearch 网格搜索，有望进一步突破 83% 的准确率。
2.  **模型融合 (Stacking)**：将逻辑回归、SVM 和随机森林的预测结果进行加权融合，通常能获得比单模型更好的结果。
3.  **深度特征挖掘**：挖掘 `Ticket` 前缀或 `Cabin` 区域的潜在信息。