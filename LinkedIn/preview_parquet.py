import polars as pl

# 设置polars显示选项，显示所有列
pl.Config.set_tbl_cols(17)  # 显示所有17列
pl.Config.set_tbl_rows(10)  # 显示10行
pl.Config.set_tbl_width_chars(200)  # 增加显示宽度

# 使用兼容的文件（转换后的文件）
df = pl.read_parquet("/home/jiwooshim/Projects/AI_talent/flowparquet_output_5k_filtered/individual_positions_5k_filtered_part_001.parquet")

# 获取前10行数据
first_10_rows = df.head(20)

# 打印前10行数据
print("\n前10行数据：")
print(first_10_rows) 

# 获取总行数
total_rows = len(df)
print(f"\n总行数：{total_rows}")

# 显示列名
print(f"\n列名：{df.columns}")

# 添加新功能：筛选user_id等于1000384的一行
filtered_df = df.filter(pl.col("user_id") == 1000384)
if len(filtered_df) > 0:
    one_filtered_row = filtered_df.head(30)
    print(f"\nuser_id等于1000384的一行数据：")
    print(one_filtered_row)
    print(f"\n符合条件的总行数：{len(filtered_df)}")
else:
    print("\n没有找到user_id等于1000384的数据")

# 将前10行保存为txt文件
# output_file = "LinkedIn/first_10_rows.txt"
# with open(output_file, 'w', encoding='utf-8') as f:
#     f.write("LinkedIn数据前10行\n")
#     f.write("=" * 50 + "\n\n")
#     f.write(f"总行数：{total_rows}\n")
#     f.write(f"列名：{df.columns}\n\n")
#     f.write("数据内容：\n")
#     f.write(str(first_10_rows))
    
# print(f"\n前10行数据已保存到：{output_file}")