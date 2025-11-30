import re
import pandas as pd

def extract_title(name):
    """从名字中提取称谓"""
    title_search = re.search(' ([A-Za-z]+)\.', name)
    if title_search:
        title = title_search.group(1)
        if title in ['Mr', 'Miss', 'Mrs', 'Master']:
            return title
        else:
            return 'Rare'
    return 'Unknown'

def add_family_features(df):
    """添加家庭相关特征"""
    df = df.copy()
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = 0
    df.loc[df['FamilySize'] == 1, 'IsAlone'] = 1
    return df