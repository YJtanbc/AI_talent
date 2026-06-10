"""
将SAS7BDAT文件转换为Parquet文件

这个程序的主要功能：

1. 用户ID过滤：
   - 从CSV文件中加载目标user_id集合
   - 只保留匹配的user_id数据行
   - 支持多种CSV格式和编码

2. 数据类型处理：
   - 自动检测和转换bytes类型的字符串为UTF-8字符串
   - 智能转换浮点数为整数（如果适用）
   - 使用可空整数类型处理NaN值

3. 分块处理：
   - 按指定行数分块读取大文件
   - 避免内存溢出问题
   - 实时显示处理进度

4. 文件输出：
   - 生成多个Parquet文件（按块分割）
   - 使用snappy压缩减少文件大小
   - 自动命名（原文件名_filtered_part_001.parquet等）

5. 报告生成：
   - 详细的转换报告
   - 包含变量信息和标签
   - 文件大小统计

6. 预览功能：
   - 转换完成后预览结果
   - 显示数据类型变化

使用方法：
1. 准备包含目标user_id的CSV文件
2. 修改csv_file_path为您的CSV文件路径
3. 修改sas_file_path为您的SAS文件路径
4. 设置output_dir为输出目录
5. 调整chunk_size根据您的内存情况
6. 运行程序

这样可以有效处理大型SAS文件，只保留需要的用户数据，并保持数据格式的正确性。
"""

import pandas as pd
import pyreadstat
import pyarrow as pyarrow
import pyarrow.parquet as pq
from datetime import datetime
import os
import numpy as np
import json
from pathlib import Path

def load_user_ids_from_csv(csv_file_path):
    """
    从CSV文件中加载user_id集合
    支持多种CSV格式：包含user_id列的文件
    """
    try:
        print(f"正在加载user_id集合从: {csv_file_path}")
        
        # 尝试不同的编码和分隔符
        encodings = ['utf-8', 'gbk', 'latin-1']
        separators = [',', ';', '\t']
        
        df = None
        for encoding in encodings:
            for sep in separators:
                try:
                    df = pd.read_csv(csv_file_path, encoding=encoding, sep=sep)
                    print(f"成功使用编码 {encoding} 和分隔符 '{sep}' 读取CSV文件")
                    break
                except Exception as e:
                    continue
            if df is not None:
                break
        
        if df is None:
            raise Exception("无法读取CSV文件，尝试了多种编码和分隔符")
        
        print(f"CSV文件形状: {df.shape}")
        print(f"CSV文件列名: {list(df.columns)}")
        
        # 查找user_id列
        user_id_column = None
        possible_names = ['user_id', 'userid', 'userId', 'USER_ID', 'UserID']
        
        for col_name in df.columns:
            if col_name.lower() in [name.lower() for name in possible_names]:
                user_id_column = col_name
                break
        
        if user_id_column is None:
            # 如果没有找到明确的user_id列，假设第一列是user_id
            user_id_column = df.columns[0]
            print(f"未找到明确的user_id列，使用第一列: {user_id_column}")
        else:
            print(f"找到user_id列: {user_id_column}")
        
        # 提取user_id并转换为int64集合
        user_ids = set(pd.to_numeric(df[user_id_column].dropna(), errors='coerce').astype('Int64').dropna())
        print(f"成功加载 {len(user_ids):,} 个唯一的user_id")
        
        # 显示前几个user_id作为示例
        sample_ids = list(user_ids)[:5]
        print(f"示例user_id: {sample_ids}")
        
        return user_ids
        
    except Exception as e:
        print(f"加载CSV文件时出错: {str(e)}")
        raise

def save_progress(output_dir, file_counter, total_rows_processed, total_filtered_rows, filter_stats_list, 
                 chunk_counter, accumulated_rows, accumulated_data=None):
    """保存处理进度，包含所有过滤统计和累积状态"""
    progress_file = os.path.join(output_dir, "progress.json")
    temp_data_file = os.path.join(output_dir, "temp_accumulated_data.parquet")
    
    progress_data = {
        "file_counter": file_counter,
        "total_rows_processed": total_rows_processed,
        "total_filtered_rows": total_filtered_rows,
        "chunk_counter": chunk_counter,
        "accumulated_rows": accumulated_rows,
        "target_rows_per_file": 5000,
        "last_update": datetime.now().isoformat(),
        "filter_statistics": filter_stats_list,
        "has_accumulated_data": False
    }
    
    # 如果有累积数据，保存到临时文件
    if accumulated_data and len(accumulated_data) > 0:
        try:
            combined_temp_df = pd.concat(accumulated_data, ignore_index=True)
            combined_temp_df.to_parquet(temp_data_file, index=False, engine='pyarrow', compression='snappy')
            progress_data["has_accumulated_data"] = True
            print(f"保存累积数据到临时文件: {accumulated_rows} 行")
        except Exception as e:
            print(f"警告: 保存累积数据失败: {e}")
            progress_data["has_accumulated_data"] = False
    else:
        # 删除可能存在的临时文件
        if os.path.exists(temp_data_file):
            os.remove(temp_data_file)
    
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(progress_data, f, indent=2, ensure_ascii=False)

def load_progress(output_dir):
    """加载处理进度和累积数据"""
    progress_file = os.path.join(output_dir, "progress.json")
    temp_data_file = os.path.join(output_dir, "temp_accumulated_data.parquet")
    
    if not os.path.exists(progress_file):
        return None
    
    with open(progress_file, 'r', encoding='utf-8') as f:
        progress_data = json.load(f)
    
    # 加载累积数据
    accumulated_data = []
    if progress_data.get("has_accumulated_data", False) and os.path.exists(temp_data_file):
        try:
            temp_df = pd.read_parquet(temp_data_file)
            accumulated_data = [temp_df]
            print(f"恢复累积数据: {len(temp_df)} 行")
        except Exception as e:
            print(f"警告: 加载累积数据失败: {e}")
            accumulated_data = []
    
    progress_data["accumulated_data"] = accumulated_data
    return progress_data

def check_existing_files(output_dir, base_name):
    """检查已存在的parquet文件，返回最后一个文件编号"""
    if not os.path.exists(output_dir):
        return 0
    
    parquet_files = [f for f in os.listdir(output_dir) if f.startswith(base_name) and f.endswith('.parquet')]
    if not parquet_files:
        return 0
    
    # 提取文件编号
    file_numbers = []
    for filename in parquet_files:
        try:
            # 从文件名中提取编号，例如：filename_part_001.parquet
            part_str = filename.replace(f"{base_name}_part_", "").replace(".parquet", "")
            file_numbers.append(int(part_str))
        except ValueError:
            continue
    
    return max(file_numbers) if file_numbers else 0

def clean_data_types(df, chunk_number, target_user_ids):
    """
    清理和转换数据类型，返回清理后的数据和过滤统计
    基于user_id集合进行过滤
    """
    df_cleaned = df.copy()
    filter_stats = {
        "chunk_number": chunk_number,
        "original_rows": len(df),
        "timestamp": datetime.now().isoformat()
    }
    
    # 首先基于user_id进行过滤
    if 'user_id' in df_cleaned.columns:
        original_row_count = len(df_cleaned)
        print(f"分块{chunk_number} - 过滤前行数: {original_row_count:,}")
        
        # 先将user_id转换为int64类型
        df_cleaned['user_id'] = pd.to_numeric(df_cleaned['user_id'], errors='coerce').astype('Int64')
        
        # 过滤只保留目标user_id集合中的行
        mask = df_cleaned['user_id'].isin(target_user_ids)
        df_cleaned = df_cleaned[mask]
        
        filtered_row_count = len(df_cleaned)
        print(f"分块{chunk_number} - user_id过滤后行数: {filtered_row_count:,}")
        
        filter_stats["user_id_filter"] = {
            "before": original_row_count,
            "after": filtered_row_count,
            "filtered_out": original_row_count - filtered_row_count,
            "target_user_count": len(target_user_ids)
        }
        
        # 如果过滤后没有数据，直接返回空DataFrame
        if filtered_row_count == 0:
            print(f"分块{chunk_number} - user_id过滤后没有数据")
            return df_cleaned, filter_stats
    else:
        print("警告: 未找到'user_id'列，跳过user_id过滤")
    
    # 处理日期列：只转换格式，不过滤任何数据
    date_columns = ['startdate', 'enddate']  # 重新定义date_columns变量
    
    # 处理startdate：只转换格式，不过滤空值和日期范围
    if 'startdate' in df_cleaned.columns:
        # 转换startdate格式（保留空值）
        df_cleaned['startdate'] = pd.to_datetime(df_cleaned['startdate'], errors='coerce').dt.date
    
    # 处理enddate：只转换格式，不过滤空值
    if 'enddate' in df_cleaned.columns:
        # 转换enddate格式（保留空值）
        df_cleaned['enddate'] = pd.to_datetime(df_cleaned['enddate'], errors='coerce').dt.date
    
    # 处理需要转换为int64的列（user_id已经在前面处理过了）
    int_columns = ['position_number']
    for col in int_columns:
        if col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].astype('Int64')  # 使用可空整数类型
    
    # 处理薪酬相关列：保留两位小数
    salary_columns = ['total_compensation', 'additional_compensation', 'start_salary', 'end_salary', 'salary']
    for col in salary_columns:
        if col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].round(2)
    
    # 处理其他列的数据类型
    for col in df_cleaned.columns:
        # 跳过已经处理过的列
        if col in date_columns + int_columns + salary_columns:
            continue
            
        # 处理bytes类型的字符串
        if df_cleaned[col].dtype == 'object':
            # 检查是否有bytes类型的数据
            sample_value = df_cleaned[col].dropna().iloc[0] if not df_cleaned[col].dropna().empty else None
            if isinstance(sample_value, bytes):
                df_cleaned[col] = df_cleaned[col].apply(
                    lambda x: x.decode('utf-8', errors='ignore') if isinstance(x, bytes) else x
                )
        
        # 处理数值类型
        elif df_cleaned[col].dtype == 'float64':
            # 检查是否可以转换为整数
            if df_cleaned[col].dropna().apply(lambda x: x.is_integer() if pd.notna(x) else True).all():
                # 如果所有非空值都是整数，转换为int64，但保留NaN
                df_cleaned[col] = df_cleaned[col].astype('Int64')  # 使用可空整数类型
    
    filter_stats["final_rows"] = len(df_cleaned)
    return df_cleaned, filter_stats

def convert_sas_to_parquet(sas_file_path, output_dir, target_user_ids, read_chunk_size=50000, target_rows_per_file=5000, resume=True):
    """
    将SAS7BDAT文件转换为多个Parquet文件
    基于user_id集合过滤数据，累积过滤后的数据，每5000条保存一个文件
    支持断点续传
    
    参数:
    - sas_file_path: SAS文件路径
    - output_dir: 输出目录
    - target_user_ids: 目标user_id集合
    - read_chunk_size: 每次从SAS文件读取的行数
    - target_rows_per_file: 每个parquet文件的目标行数
    - resume: 是否从上次中断的位置继续处理
    """
    try:
        print(f"\n开始转换: {sas_file_path}")
        print(f"输出目录: {output_dir}")
        print(f"目标user_id数量: {len(target_user_ids):,}")
        print(f"读取块大小: {read_chunk_size} 行")
        print(f"每个输出文件目标行数: {target_rows_per_file} 行")
        print(f"恢复模式: {'启用' if resume else '禁用'}")
        print(f"开始时间: {datetime.now()}")
        
        # 创建输出目录
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        base_name = Path(sas_file_path).stem
        
        # 初始化变量
        accumulated_data = []  # 累积的DataFrame列表
        accumulated_rows = 0   # 累积的行数
        file_counter = 1       # 输出文件计数
        chunk_counter = 0      # 读取块计数
        total_rows_processed = 0  # 总处理行数
        total_filtered_rows = 0   # 总过滤后行数
        filter_stats_list = []   # 所有过滤统计
        skip_chunks = 0        # 需要跳过的分块数
        
        # 检查是否需要恢复处理
        if resume:
            progress_data = load_progress(output_dir)
            if progress_data:
                print(f"\n发现进度文件，上次更新时间: {progress_data['last_update']}")
                file_counter = progress_data.get("file_counter", 1)
                total_rows_processed = progress_data.get("total_rows_processed", 0)
                total_filtered_rows = progress_data.get("total_filtered_rows", 0)
                chunk_counter = progress_data.get("chunk_counter", 0)
                accumulated_rows = progress_data.get("accumulated_rows", 0)
                filter_stats_list = progress_data.get("filter_statistics", [])
                accumulated_data = progress_data.get("accumulated_data", [])
                skip_chunks = chunk_counter
                
                print(f"恢复状态:")
                print(f"  已处理分块数: {chunk_counter}")
                print(f"  总处理行数: {total_rows_processed:,}")
                print(f"  总过滤后行数: {total_filtered_rows:,}")
                print(f"  累积行数: {accumulated_rows}")
                print(f"  下一个文件编号: {file_counter}")
                
                if accumulated_rows > 0:
                    print(f"  有未完成的累积数据: {accumulated_rows} 行")
        
        # 分块读取和处理
        print(f"\n开始分块读取和处理...")
        if skip_chunks > 0:
            print(f"将跳过前 {skip_chunks} 个分块")
        
        reader_kwargs = {'format': 'sas7bdat', 'chunksize': read_chunk_size}
        current_chunk = 0
        
        for chunk_df in pd.read_sas(sas_file_path, **reader_kwargs):
            current_chunk += 1
            
            # 跳过已处理的分块
            if current_chunk <= skip_chunks:
                continue
            
            chunk_counter += 1
            total_rows_processed += len(chunk_df)
            
            print(f"\n=== 处理分块 {chunk_counter} ===")
            
            # 清理数据类型并获取过滤统计
            chunk_df_cleaned, filter_stats = clean_data_types(chunk_df, chunk_counter, target_user_ids)
            filter_stats_list.append(filter_stats)
            
            # 如果有过滤后的数据，添加到累积列表
            if len(chunk_df_cleaned) > 0:
                accumulated_data.append(chunk_df_cleaned)
                accumulated_rows += len(chunk_df_cleaned)
                total_filtered_rows += len(chunk_df_cleaned)
                print(f"累积行数: {accumulated_rows} / {target_rows_per_file}")
                
                # 检查是否达到目标行数
                if accumulated_rows >= target_rows_per_file:
                    # 合并累积的数据
                    combined_df = pd.concat(accumulated_data, ignore_index=True)
                    
                    # 如果超过目标行数，取前target_rows_per_file行
                    if len(combined_df) > target_rows_per_file:
                        save_df = combined_df.iloc[:target_rows_per_file].copy()
                        remaining_df = combined_df.iloc[target_rows_per_file:].copy()
                        
                        # 保存文件
                        output_file = os.path.join(output_dir, f"{base_name}_5k_filtered_part_{file_counter:03d}.parquet")
                        save_df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
                        
                        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
                        print(f"✓ 已保存文件 {file_counter}: {output_file}")
                        print(f"  文件大小: {file_size_mb:.2f} MB, 行数: {len(save_df):,}")
                        
                        # 重置累积变量，保留剩余数据
                        accumulated_data = [remaining_df] if len(remaining_df) > 0 else []
                        accumulated_rows = len(remaining_df)
                        file_counter += 1
                    else:
                        # 正好达到目标行数
                        output_file = os.path.join(output_dir, f"{base_name}_5k_filtered_part_{file_counter:03d}.parquet")
                        combined_df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
                        
                        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
                        print(f"✓ 已保存文件 {file_counter}: {output_file}")
                        print(f"  文件大小: {file_size_mb:.2f} MB, 行数: {len(combined_df):,}")
                        
                        # 重置累积变量
                        accumulated_data = []
                        accumulated_rows = 0
                        file_counter += 1
            else:
                print(f"分块{chunk_counter}过滤后无数据")
            
            # 保存进度（包含累积数据）
            save_progress(output_dir, file_counter, total_rows_processed, total_filtered_rows, 
                         filter_stats_list, chunk_counter, accumulated_rows, accumulated_data)
            
            # 测试模式：找到第一个有匹配的分块或处理50个分块后停止
            # if len(chunk_df_cleaned) > 0 :  # 测试模式
            #     print(f"\n*** 测试模式：找到第一个有匹配的分块（分块{chunk_counter}），停止处理 ***")
            #     break
            
            # 内存管理
            del chunk_df
            del chunk_df_cleaned
            import gc
            gc.collect()
        
        # 处理剩余的累积数据
        if accumulated_rows > 0:
            combined_df = pd.concat(accumulated_data, ignore_index=True)
            output_file = os.path.join(output_dir, f"{base_name}_5k_filtered_part_{file_counter:03d}_final.parquet")
            combined_df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
            
            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"✓ 已保存最终文件: {output_file}")
            print(f"  文件大小: {file_size_mb:.2f} MB, 行数: {len(combined_df):,}")
            
            # 清理临时文件
            temp_data_file = os.path.join(output_dir, "temp_accumulated_data.parquet")
            if os.path.exists(temp_data_file):
                os.remove(temp_data_file)
        
        print(f"\n=== 转换完成! ===")
        print(f"总共读取分块数: {chunk_counter}")
        print(f"总处理行数: {total_rows_processed:,}")
        print(f"总过滤后行数: {total_filtered_rows:,}")
        print(f"生成文件数: {file_counter - 1 + (1 if accumulated_rows > 0 else 0)}")
        print(f"过滤率: {(total_filtered_rows/total_rows_processed*100):.2f}%" if total_rows_processed > 0 else "过滤率: 0%")
        print(f"结束时间: {datetime.now()}")
        
    except KeyboardInterrupt:
        print(f"\n检测到中断信号...")
        print(f"当前已处理 {total_rows_processed:,} 行，过滤后 {total_filtered_rows:,} 行")
        print(f"累积数据: {accumulated_rows} 行")
        save_progress(output_dir, file_counter, total_rows_processed, total_filtered_rows, 
                     filter_stats_list, chunk_counter, accumulated_rows, accumulated_data)
        print(f"进度已保存，下次运行时将从第 {chunk_counter + 1} 个分块继续处理")
        
    except Exception as e:
        print(f"转换过程中出错: {str(e)}")
        save_progress(output_dir, file_counter, total_rows_processed, total_filtered_rows, 
                     filter_stats_list, chunk_counter, accumulated_rows, accumulated_data)
        import traceback
        traceback.print_exc()

def clean_resume_files(output_dir):
    """清理恢复相关的文件，重新开始处理"""
    progress_file = os.path.join(output_dir, "progress.json")
    temp_data_file = os.path.join(output_dir, "temp_accumulated_data.parquet")
    
    if os.path.exists(progress_file):
        os.remove(progress_file)
        print("已删除进度文件")
    
    if os.path.exists(temp_data_file):
        os.remove(temp_data_file)
        print("已删除临时累积数据文件")
    
    # 可选：删除所有parquet文件
    if os.path.exists(output_dir):
        parquet_files = [f for f in os.listdir(output_dir) if f.endswith('.parquet')]
        for file in parquet_files:
            os.remove(os.path.join(output_dir, file))
        print(f"已删除 {len(parquet_files)} 个parquet文件")

def generate_conversion_report(sas_file_path, output_dir, meta, num_files):
    """
    生成转换报告
    """
    report_file = os.path.join(output_dir, "conversion_report.txt")
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"SAS to Parquet 转换报告\n")
        f.write(f"=" * 50 + "\n\n")
        f.write(f"源文件: {sas_file_path}\n")
        f.write(f"输出目录: {output_dir}\n")
        f.write(f"转换时间: {datetime.now()}\n\n")
        
        f.write(f"文件信息:\n")
        f.write(f"- 总行数: {meta.number_rows:,}\n")
        f.write(f"- 总列数: {meta.number_columns}\n")
        f.write(f"- 生成文件数: {num_files}\n\n")
        
        f.write(f"变量信息:\n")
        for i, col_name in enumerate(meta.column_names):
            label = meta.column_labels[i] if meta.column_labels and i < len(meta.column_labels) else "无标签"
            f.write(f"- {col_name}: {label}\n")
        
        f.write(f"\n生成的Parquet文件:\n")
        base_name = Path(sas_file_path).stem
        for i in range(1, num_files + 1):
            filename = f"{base_name}_part_{i:03d}.parquet"
            file_path = os.path.join(output_dir, filename)
            if os.path.exists(file_path):
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                f.write(f"- {filename} ({size_mb:.2f} MB)\n")
    
    print(f"转换报告已保存: {report_file}")

def preview_parquet_files(output_dir):
    """
    预览生成的Parquet文件
    """
    print(f"\n预览生成的Parquet文件:")
    parquet_files = [f for f in os.listdir(output_dir) if f.endswith('.parquet')]
    
    if parquet_files:
        # 设置pandas显示选项，显示所有列和行
        pd.set_option('display.max_columns', None)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', None)
        
        # 读取第一个文件预览
        first_file = os.path.join(output_dir, sorted(parquet_files)[0])
        df = pd.read_parquet(first_file)
        
        print(f"\n第一个文件 ({sorted(parquet_files)[0]}) 预览:")
        print(f"形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        print(f"\n前5行:")
        print(df.head())
        
        print(f"\n数据类型:")
        for col, dtype in df.dtypes.items():
            print(f"  {col}: {dtype}")
    else:
        print("未找到Parquet文件")

if __name__ == "__main__":
    # 配置参数
    sas_file_path = "/mnt/nas/HagyeongChun/AI Talent/LinkedIn/individual_positions.sas7bdat"
    csv_file_path = "/home/jiwooshim/Projects/AI_talent/LinkedIn/ai_talent_user_ids_Hongkong.csv"  # 包含目标user_id的CSV文件路径
    output_dir = "./flowparquet_output_5k_filtered"
    read_chunk_size = 50000   # 每次从SAS文件读取5万行
    target_rows_per_file = 5000  # 每个输出文件包含5000行有效数据
    
    # 加载目标user_id集合
    try:
        target_user_ids = load_user_ids_from_csv(csv_file_path)
        print(f"成功加载 {len(target_user_ids):,} 个目标user_id")
    except Exception as e:
        print(f"加载user_id失败: {e}")
        print("请确保CSV文件存在且格式正确")
        exit(1)
    
    # 选择模式
    print("请选择运行模式:")
    print("1. 继续之前的处理 (默认)")
    print("2. 重新开始处理") 
    print("3. 清理并重新开始")
    
    choice = input("请输入选项 (1/2/3, 默认为1): ").strip()
    
    if choice == "2":
        # 重新开始处理
        convert_sas_to_parquet(
            sas_file_path=sas_file_path,
            output_dir=output_dir,
            target_user_ids=target_user_ids,
            read_chunk_size=read_chunk_size,
            target_rows_per_file=target_rows_per_file,
            resume=False
        )
    elif choice == "3":
        # 清理并重新开始
        clean_resume_files(output_dir)
        convert_sas_to_parquet(
            sas_file_path=sas_file_path,
            output_dir=output_dir,
            target_user_ids=target_user_ids,
            read_chunk_size=read_chunk_size,
            target_rows_per_file=target_rows_per_file,
            resume=False
        )
    else:
        # 默认：继续之前的处理
        convert_sas_to_parquet(
            sas_file_path=sas_file_path,
            output_dir=output_dir,
            target_user_ids=target_user_ids,
            read_chunk_size=read_chunk_size,
            target_rows_per_file=target_rows_per_file,
            resume=True
        )
    
    # 预览功能已关闭
    preview_parquet_files(output_dir)
    
    print("处理完成!") 