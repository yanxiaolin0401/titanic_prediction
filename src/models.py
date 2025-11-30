import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

# 引入项目要求的6种算法
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from src import config

class ModelTrainer:
    def __init__(self, train_file_path):
        # 1. 加载处理后的数据
        self.df = pd.read_csv(train_file_path)
        self.X = self.df.drop(columns=['Survived'])
        self.y = self.df['Survived']
        
        # 2. 初始化6种模型
        # 注意：SVM 需要 probability=True 才能计算 AUC
        # 逻辑回归增加 max_iter 防止警告
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED),
            "LDA": LinearDiscriminantAnalysis(),
            "Decision Tree": DecisionTreeClassifier(random_state=config.RANDOM_SEED),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_SEED),
            "SVM": SVC(probability=True, random_state=config.RANDOM_SEED),
            "KNN": KNeighborsClassifier(n_neighbors=5)
        }
        
        self.results = []

    def train_and_evaluate(self):
        """
        使用交叉验证训练所有模型并计算指标
        """
        print(f"开始训练 {len(self.models)} 个模型，使用 5折交叉验证...\n")
        
        # 定义评分指标
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        for name, model in self.models.items():
            # 使用 StratifiedKFold 保持类别比例一致
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
            
            # 交叉验证计算 (返回字典)
            cv_results = cross_validate(model, self.X, self.y, cv=cv, scoring=scoring)
            
            # 计算平均值并存储结果
            
            self.results.append({
                "Model": name,
                "Accuracy": cv_results['test_accuracy'].mean(),
                "Error Rate": 1 - cv_results['test_accuracy'].mean(),
                "Precision": cv_results['test_precision'].mean(),
                "Recall": cv_results['test_recall'].mean(),
                "F1 Score": cv_results['test_f1'].mean(),
                "AUC": cv_results['test_roc_auc'].mean()
            })
            
        return pd.DataFrame(self.results)

    def plot_performance_comparison(self):
        """
        可视化：绘制各模型指标对比图 (柱状图)
        """
        results_df = pd.DataFrame(self.results)
        
        # 将数据转换为长格式以便绘图
        melted_df = results_df.melt(id_vars="Model", 
                                    value_vars=["Accuracy", "F1 Score", "AUC"],
                                    var_name="Metric", value_name="Score")
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x="Model", y="Score", hue="Metric", data=melted_df, palette="viridis")
        plt.title("Model Performance Comparison (CV Average)")
        plt.ylim(0, 1.0)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        save_path = config.FIGURES_DIR / "model_comparison.png"
        plt.savefig(save_path)
        print(f"性能对比图已保存至: {save_path}")
        plt.close()

    def plot_roc_curves(self):
        """
        可视化：绘制 ROC 曲线对比图
        注意：为了绘制平滑的 ROC 曲线，我们这里简单地划分一个验证集，而不是从 CV 中提取。
        """
        # 划分 20% 作为验证集用于绘图
        X_train, X_val, y_train, y_val = train_test_split(
            self.X, self.y, test_size=0.2, random_state=config.RANDOM_SEED, stratify=self.y
        )
        
        plt.figure(figsize=(10, 8))
        
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_probs = model.predict_proba(X_val)[:, 1] # 获取正类概率
            
            fpr, tpr, _ = roc_curve(y_val, y_probs)
            auc_score = roc_auc_score(y_val, y_probs)
            
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.2f})')
            
        plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve Comparison')
        plt.legend(loc='lower right')
        
        save_path = config.FIGURES_DIR / "roc_curves.png"
        plt.savefig(save_path)
        print(f"ROC 曲线图已保存至: {save_path}")
        plt.close()
        
    def get_best_model_and_train(self, metric="Accuracy"):
        """
        根据指定指标选择最佳模型，并在全量数据上重新训练。
        
        Args:
            metric (str): 用于评判的指标，如 'Accuracy' 或 'F1 Score'
            
        Returns:
            model: 训练好的最佳模型实例
            name: 最佳模型的名称
        """
        if not self.results:
            raise ValueError("请先调用 train_and_evaluate() 进行模型评估")
            
        # 1. 找到指标最高的模型
        best_row = max(self.results, key=lambda x: x[metric])
        best_model_name = best_row['Model']
        best_score = best_row[metric]
        
        print(f"\n[自动选择] 表现最好的模型是: {best_model_name} ({metric}: {best_score:.4f})")
        print(f"正在使用全量训练数据重新训练 {best_model_name}...")
        
        # 2. 获取模型实例并重新训练
        model = self.models[best_model_name]
        model.fit(self.X, self.y)
        
        # 3. 保存模型到 models/ 目录
        save_path = config.MODELS_DIR / f"best_model_{best_model_name.replace(' ', '_')}.pkl"
        joblib.dump(model, save_path)
        print(f"[已保存] 模型文件: {save_path}")
        
        return model, best_model_name

# 方便单独运行测试
if __name__ == "__main__":
    file_path = config.PROCESSED_DATA_DIR / "train_processed.csv"
    if file_path.exists():
        trainer = ModelTrainer(file_path)
        df_res = trainer.train_and_evaluate()
        print("\n最终评估结果:\n", df_res)
        trainer.plot_performance_comparison()
        trainer.plot_roc_curves()
    else:
        print("请先运行 main.py 完成数据预处理！")