#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并parquet文件工具

功能：
1. 将目录中的所有parquet文件按文件名顺序合并成一个文件
2. 支持两种合并方式：标准合并和高效合并
3. 自动排序、内存管理、进度显示
4. 完整的错误处理和预览功能

使用方法：
python merge_parquet_files.py
"""

import pandas as pd
import os
import glob
import re
from datetime import datetime
from pathlib import Path

def merge_parquet_files(input_dir, output_file=None, chunk_size=50):
    """
    将目录中的所有parquet文件按文件名顺序合并成一个parquet文件
    
    参数:
    - input_dir: 输入目录路径
    - output_file: 输出文件路径（如果不指定，会自动生成）
    - chunk_size: 每次合并的文件数量，用于内存管理
    """
    
    print(f"开始合并parquet文件...")
    print(f"输入目录: {input_dir}")
    print(f"开始时间: {datetime.now()}")
    
    # 获取所有parquet文件
    parquet_files = glob.glob(os.path.join(input_dir, "*.parquet"))
    
    if not parquet_files:
        print("未找到任何parquet文件")
        return
    
    # 按文件名中的数字排序
    def extract_number(filename):
        match = re.search(r'part_(\d+)', filename)
        if match:
            return int(match.group(1))
        return 0
    
    parquet_files.sort(key=extract_number)
    
    print(f"找到 {len(parquet_files)} 个parquet文件")
    
    # 设置输出文件路径
    if output_file is None:
        output_file = os.path.join(input_dir, "merged_data.parquet")
    
    # 分批处理文件以管理内存
    all_dataframes = []
    total_rows = 0
    
    try:
        for i, file_path in enumerate(parquet_files):
            print(f"正在读取文件 {i+1}/{len(parquet_files)}: {os.path.basename(file_path)}")
            
            # 读取单个文件
            df = pd.read_parquet(file_path)
            all_dataframes.append(df)
            total_rows += len(df)
            
            # 每处理chunk_size个文件或到达最后一个文件时进行合并
            if (i + 1) % chunk_size == 0 or i == len(parquet_files) - 1:
                print(f"  合并前 {len(all_dataframes)} 个DataFrame...")
                
                # 合并当前批次的DataFrame
                if len(all_dataframes) > 1:
                    combined_df = pd.concat(all_dataframes, ignore_index=True)
                else:
                    combined_df = all_dataframes[0]
                
                # 如果这是第一批，直接保存；否则追加到现有文件
                if i < chunk_size:
                    # 第一批，创建新文件
                    combined_df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
                    print(f"  已保存 {len(combined_df):,} 行到新文件")
                else:
                    # 后续批次，读取现有文件并合并
                    existing_df = pd.read_parquet(output_file)
                    final_df = pd.concat([existing_df, combined_df], ignore_index=True)
                    final_df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
                    print(f"  已追加 {len(combined_df):,} 行，总计 {len(final_df):,} 行")
                    del existing_df, final_df
                
                # 清理内存
                del all_dataframes, combined_df
                all_dataframes = []
                
                # 强制垃圾回收
                import gc
                gc.collect()
        
        # 获取最终文件信息
        final_df = pd.read_parquet(output_file)
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        
        print(f"\n=== 合并完成! ===")
        print(f"输出文件: {output_file}")
        print(f"文件大小: {file_size_mb:.2f} MB")
        print(f"总行数: {len(final_df):,}")
        print(f"总列数: {len(final_df.columns)}")
        print(f"列名: {list(final_df.columns)}")
        print(f"结束时间: {datetime.now()}")
        
        # 显示前几行预览
        print(f"\n前5行预览:")
        print(final_df.head())
        
        return output_file
        
    except Exception as e:
        print(f"合并过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def merge_parquet_files_efficient(input_dir, output_file=None):
    """
    更高效的合并方法，使用pyarrow直接处理，减少内存占用
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    
    print(f"开始高效合并parquet文件...")
    print(f"输入目录: {input_dir}")
    print(f"开始时间: {datetime.now()}")
    
    # 获取所有parquet文件
    parquet_files = glob.glob(os.path.join(input_dir, "*.parquet"))
    
    if not parquet_files:
        print("未找到任何parquet文件")
        return
    
    # 按文件名中的数字排序
    def extract_number(filename):
        match = re.search(r'part_(\d+)', filename)
        if match:
            return int(match.group(1))
        return 0
    
    parquet_files.sort(key=extract_number)
    
    print(f"找到 {len(parquet_files)} 个parquet文件")
    
    # 设置输出文件路径
    if output_file is None:
        output_file = os.path.join(input_dir, "individual_positions_flow_Hongkong.parquet")
    
    try:
        # 创建parquet写入器
        schema = None
        writer = None
        total_rows = 0
        
        for i, file_path in enumerate(parquet_files):
            print(f"正在处理文件 {i+1}/{len(parquet_files)}: {os.path.basename(file_path)}")
            
            # 读取parquet文件
            table = pq.read_table(file_path)
            
            # 如果是第一个文件，创建写入器
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(output_file, schema, compression='snappy')
            
            # 写入数据
            writer.write_table(table)
            total_rows += len(table)
            
            if (i + 1) % 50 == 0:
                print(f"  已处理 {i+1} 个文件，累计 {total_rows:,} 行")
        
        # 关闭写入器
        if writer:
            writer.close()
        
        # 获取最终文件信息
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        
        print(f"\n=== 高效合并完成! ===")
        print(f"输出文件: {output_file}")
        print(f"文件大小: {file_size_mb:.2f} MB")
        print(f"总行数: {total_rows:,}")
        print(f"结束时间: {datetime.now()}")
        
        # 兼容性预览 - 使用pyarrow读取前几行
        try:
            print(f"\n前5行预览:")
            # 使用pyarrow读取表格然后转换为pandas DataFrame
            table = pq.read_table(output_file)
            df_preview = table.slice(0, 5).to_pandas()  # 取前5行
            print(df_preview)
        except Exception as preview_error:
            print(f"预览功能跳过 (兼容性问题): {preview_error}")
            print("文件已成功合并，可以使用其他工具查看内容")
        
        return output_file
        
    except Exception as e:
        print(f"合并过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """主函数"""
    # 配置参数
    input_directory = "/home/jiwooshim/Projects/AI_talent/flowparquet_output_5k_filtered"
    
    print("Parquet文件合并工具")
    print("=" * 50)
    print(f"输入目录: {input_directory}")
    print()
    
    print("请选择合并方法:")
    print("1. 标准合并 (使用pandas)")
    print("2. 高效合并 (使用pyarrow，推荐)")
    print()
    
    choice = input("请输入选项 (1/2, 默认为2): ").strip()
    
    if choice == "1":
        print("\n使用标准合并方法...")
        output_file = merge_parquet_files(input_directory)
    else:
        print("\n使用高效合并方法...")
        output_file = merge_parquet_files_efficient(input_directory)
    
    if output_file:
        print(f"\n✓ 合并文件已保存到: {output_file}")
    else:
        print("\n✗ 合并失败")

if __name__ == "__main__":
    main() 