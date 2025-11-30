import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from src import config
from src import feature_eng  # <--- 导入新模块

class TitanicPreprocessor:
    def __init__(self):
        self.age_median = None
        self.fare_median = None
        self.embarked_mode = None
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        """计算统计量"""
        df = X.copy()
        self.age_median = df['Age'].median()
        self.fare_median = df['Fare'].median()
        self.embarked_mode = df['Embarked'].mode()[0]
        return self

    def transform(self, X, y=None):
        df = X.copy()
        
        # 1. 特征工程 (调用 feature_eng 模块)
        df['Title'] = df['Name'].apply(feature_eng.extract_title)
        df = feature_eng.add_family_features(df)
        
        # 2. 映射 Title
        title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3, "Master": 4, "Rare": 5, "Unknown": 0}
        df['Title'] = df['Title'].map(title_mapping)
        
        # 3. 缺失值处理
        df['Age'] = df['Age'].fillna(self.age_median)
        df['Fare'] = df['Fare'].fillna(self.fare_median)
        df['Embarked'] = df['Embarked'].fillna(self.embarked_mode)
        
        # 4. 编码
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1}).astype(int)
        df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2}).astype(int)
        
        # 5. 丢弃列
        drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        return df

    def fit_transform_scaler(self, df):
        cols_to_scale = ['Age', 'Fare', 'FamilySize']
        df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
        return df
        
    def transform_scaler(self, df):
        cols_to_scale = ['Age', 'Fare', 'FamilySize']
        df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
        return df