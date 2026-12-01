import pandas as pd

# First time only, install pyarrow if not already installed
# !pip install pyarrow

# Read the Parquet file
df = pd.read_parquet(r"C:\dataset_300_output\dataset_300_combined.parquet")

print(df.shape)          # Should print (215718, 20)
print(df.columns.tolist())
print(df.head(1000))