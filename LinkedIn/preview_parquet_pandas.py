#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用pandas预览parquet文件
由于polars兼容性问题，改用pandas读取文件
"""

import pandas as pd
import sys

# 设置pandas显示选项，显示所有列
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 20)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 50)

print("=== 使用pandas预览parquet文件 ===")

try:
    # 读取parquet文件
    df = pd.read_parquet("/home/jiwooshim/Projects/AI_talent/flowparquet_output_5k_filtered/individual_positions_flow_Hongkong.parquet")
    
    # 获取前10行数据
    first_10_rows = df.head(30)
    
    # 打印前10行数据
    print("\n前20行数据：")
    print(first_10_rows)
    
    # 获取总行数
    total_rows = len(df)
    print(f"\n总行数：{total_rows:,}")
    
    # 显示列名
    print(f"\n列名：{list(df.columns)}")
    
    # 显示数据类型
    print(f"\n数据类型：")
    print(df.dtypes)
    
    # 筛选user_id等于1015468的数据
    print(f"\n=== 筛选user_id等于1015468的数据 ===")
    filtered_df = df[df['user_id'] == 1015468]
    
    if len(filtered_df) > 0:
        print(f"找到 {len(filtered_df)} 条符合条件的数据：")
        print(filtered_df.head(30))
    else:
        print("没有找到user_id等于1015468的数据")
        
        # 显示一些user_id的示例
        print("\n数据中的user_id示例：")
        print(df['user_id'].head(20).tolist())
        
        # 显示user_id的统计信息
        print(f"\nuser_id唯一值数量：{df['user_id'].nunique():,}")
        print(f"user_id最小值：{df['user_id'].min()}")
        print(f"user_id最大值：{df['user_id'].max()}")
    
    # 将前10行保存为txt文件
    print(f"\n=== 保存预览数据 ===")
    output_file = "./LinkedIn/preview_first_20_rows.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=== 前20行数据 ===\n")
        f.write(str(first_10_rows))
        f.write(f"\n\n=== 基本信息 ===\n")
        f.write(f"总行数：{total_rows:,}\n")
        f.write(f"列名：{list(df.columns)}\n")
        f.write(f"数据类型：\n{df.dtypes}\n")
        
        if len(filtered_df) > 0:
            f.write(f"\n=== user_id=1000384的数据 ===\n")
            f.write(str(filtered_df.head(30)))
    
    print(f"预览数据已保存到：{output_file}")
    
except Exception as e:
    print(f"读取文件时出错：{e}")
    import traceback
    traceback.print_exc() 