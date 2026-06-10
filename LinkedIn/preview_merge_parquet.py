import pandas as pd
df = pd.read_parquet('/home/jiwooshim/Projects/AI_talent/flowparquet_output_5k_filtered/individual_positions_flow_Hongkong.parquet')
print(f"文件行数: {len(df)}")
print(f"文件列数: {len(df.columns)}")
print(df.head())