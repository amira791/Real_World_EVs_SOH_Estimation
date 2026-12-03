import pandas as pd

PARQUET_PATH = r"C:\Users\admin\Desktop\DR2\16 Contributions\Contr05\real-dataset\dataset_300_combined_with_missing.parquet"

def display_all(path, n_rows=1000):
    print(f"Loading dataset from: {path}")
    df = pd.read_parquet(path)
    
    # Get the first 1000 rows
    df_sample = df.head(n_rows)
    
    # Configure pandas to show ALL columns and NOT truncate long strings
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_colwidth', None) 
    pd.set_option('display.width', 2000) # Wide terminal output
    
    print(f"\nDisplaying first {n_rows} rows with ALL columns:\n")
    print(df_sample.to_string(index=False))

if __name__ == "__main__":
    display_all(PARQUET_PATH, n_rows=1000)