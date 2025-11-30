import pandas as pd
import os
from src import config

def load_raw_data():
    """
    加载原始的训练集和测试集数据。
    
    Returns:
        tuple: (train_df, test_df) 两个 pandas DataFrame
    """
    train_path = config.TRAIN_DATA_FILE
    test_path = config.TEST_DATA_FILE

    # 检查文件是否存在
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"错误: 找不到训练数据文件: {train_path}。请确保文件已放入 data/raw/ 目录。")
    
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"错误: 找不到测试数据文件: {test_path}。请确保文件已放入 data/raw/ 目录。")

    print(f"正在加载数据...\n训练集: {train_path}\n测试集: {test_path}")

    # 读取 CSV
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"加载成功! 训练集形状: {train_df.shape}, 测试集形状: {test_df.shape}")
    
    return train_df, test_df

if __name__ == "__main__":
    # 模块内测试代码
    try:
        train, test = load_raw_data()
        print("\n数据预览 (前5行):")
        print(train.head())
    except Exception as e:
        print(e)