import os
from pathlib import Path

# 1. 获取项目根目录的绝对路径
# __file__ 是当前文件 (src/config.py) 的路径
# .parent 是 src 目录
# .parent.parent 是 titanic_prediction 根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 2. 定义数据目录
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# 3. 定义具体的数据文件路径
TRAIN_DATA_FILE = RAW_DATA_DIR / "train.csv"
TEST_DATA_FILE = RAW_DATA_DIR / "test.csv"

# 4. 定义模型保存目录
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# 5. 确保必要的目录存在 (如果不存在则自动创建)
# 这对于 output 目录（如 models, processed）非常有用
def make_dirs():
    dirs = [PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

# 自动执行目录创建
make_dirs()

# 6. 其他全局配置
RANDOM_SEED = 42  # 保证结果可复现