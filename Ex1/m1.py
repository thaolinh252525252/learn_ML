import pandas as pd

# # Bỏ giới hạn số cột và hàng
# pd.set_option('display.max_columns', None)
# pd.set_option('display.max_rows', None)

data = pd.read_csv("/mnt/e/ML/Datasets-20250715T040457Z-1-001/Datasets/diabetes.csv")

stats = data.describe()

print(stats)