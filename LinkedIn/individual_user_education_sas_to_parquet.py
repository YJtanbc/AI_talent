"""
将SAS7BDAT文件转换为Parquet文件，根据参考文件过滤user_id

这个程序的主要功能：

1. 数据类型处理：
   - 自动检测和转换bytes类型的字符串为UTF-8字符串
   - 智能转换浮点数为整数（如果适用）
   - 使用可空整数类型处理NaN值

2. 数据过滤：
   - 根据参考文件中的user_id列表过滤数据
   - 只保留在参考文件中存在的user_id

3. 分块处理：
   - 按指定行数分块读取大文件
   - 避免内存溢出问题
   - 实时显示处理进度

4. 文件输出：
   - 生成多个Parquet文件（按块分割）
   - 使用snappy压缩减少文件大小
   - 自动命名（原文件名_part_001.parquet等）

5. 报告生成：
   - 详细的转换报告
   - 包含变量信息和标签
   - 文件大小统计

6. 预览功能：
   - 转换完成后预览结果
   - 显示数据类型变化

使用方法：
1. 修改sas_file_path为您的SAS文件路径
2. 修改reference_file_path为参考文件路径
3. 设置output_dir为输出目录
4. 调整chunk_size根据您的内存情况
5. 运行程序

这样可以有效处理大型SAS文件，只保留需要的user_id数据，并保持数据格式的正确性。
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

def load_reference_user_ids(reference_file_path):
    """
    从参考文件中加载user_id列表
    
    参数:
    - reference_file_path: 参考文件路径
    
    返回:
    - user_ids_set: user_id的集合，用于快速查找
    """
    print(f"\n正在加载参考文件: {reference_file_path}")
    
    try:
        # 读取参考文件
        reference_df = pd.read_parquet(reference_file_path)
        
        # 获取user_id列
        if 'user_id' not in reference_df.columns:
            raise ValueError("参考文件中没有找到user_id列")
        
        # 转换为集合以便快速查找
        user_ids_set = set(reference_df['user_id'].dropna().astype(int))
        
        print(f"参考文件信息:")
        print(f"  总行数: {len(reference_df):,}")
        print(f"  唯一user_id数量: {len(user_ids_set):,}")
        print(f"  user_id范围: {min(user_ids_set)} - {max(user_ids_set)}")
        
        return user_ids_set
        
    except Exception as e:
        print(f"❌ 加载参考文件失败: {str(e)}")
        raise

def save_progress(output_dir, file_counter, total_rows_processed, total_filtered_rows, filter_stats_list, 
                 chunk_counter, accumulated_rows, accumulated_data=None, chunk_size=None):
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
        "chunk_size": chunk_size,  # 保存chunk_size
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

def clean_data_types(df, chunk_number, reference_user_ids):
    """
    清理和转换数据类型，处理教育数据的列
    - user_id: float64 → int64
    - education_number: float64 → int64
    - startdate: float64 → 日期，只保留年月日
    - enddate: float64 → 日期，只保留年月日
    - degree: object → string
    - field: object → string
    - world_rank: float64 → int64
    - us_rank: float64 → int64
    - university_country: object → string
    - university_location: object → string
    
    参数:
    - df: 输入DataFrame
    - chunk_number: 分块编号
    - reference_user_ids: 参考user_id集合
    """
    df_cleaned = df.copy()
    filter_stats = {
        "chunk_number": chunk_number,
        "original_rows": len(df),
        "timestamp": datetime.now().isoformat()
    }
    
    print(f"分块{chunk_number} - 原始行数: {len(df_cleaned):,}")
    
    # 处理整数列 - 转换为int64
    int_columns = ['user_id', 'education_number', 'world_rank', 'us_rank']
    for col in int_columns:
        if col in df_cleaned.columns:
            try:
                # 先转换为float处理NaN，然后转换为可空整数类型
                df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
                df_cleaned[col] = df_cleaned[col].astype('Int64')  # 使用可空整数类型
                # print(f"  {col}列已转换为Int64")
            except Exception as e:
                print(f"  警告: {col}列转换失败: {e}")
    
    # 根据参考user_id过滤数据
    rows_before_filter = len(df_cleaned)
    if 'user_id' in df_cleaned.columns and reference_user_ids:
        # 过滤出在参考文件中存在的user_id
        df_cleaned = df_cleaned[df_cleaned['user_id'].isin(reference_user_ids)]
        rows_after_filter = len(df_cleaned)
        
        print(f"  user_id过滤:")
        print(f"    过滤前: {rows_before_filter:,} 行")
        print(f"    过滤后: {rows_after_filter:,} 行")
        print(f"    保留率: {(rows_after_filter/rows_before_filter*100):.2f}%" if rows_before_filter > 0 else "保留率: 0%")
        
        filter_stats["rows_before_user_filter"] = rows_before_filter
        filter_stats["rows_after_user_filter"] = rows_after_filter
        filter_stats["filter_rate"] = (rows_after_filter/rows_before_filter*100) if rows_before_filter > 0 else 0
    
    # 处理startdate：只转换格式，不过滤空值
    if 'startdate' in df_cleaned.columns:
        try:
            # 转换startdate格式（保留空值）
            df_cleaned['startdate'] = pd.to_datetime(df_cleaned['startdate'], errors='coerce').dt.date
            # print(f"  startdate列已转换为date格式")
        except Exception as e:
            print(f"  警告: startdate列转换失败: {e}")
    
    # 处理enddate：只转换格式，不过滤空值
    if 'enddate' in df_cleaned.columns:
        try:
            # 转换enddate格式（保留空值）
            df_cleaned['enddate'] = pd.to_datetime(df_cleaned['enddate'], errors='coerce').dt.date
            # print(f"  enddate列已转换为date格式")
        except Exception as e:
            print(f"  警告: enddate列转换失败: {e}")
    
    # 处理字符串列 - 转换为string
    string_columns = ['university_name','degree', 'field', 'university_country', 'university_location']
    for col in string_columns:
        if col in df_cleaned.columns:
            try:
                # 处理bytes类型的字符串
                if df_cleaned[col].dtype == 'object':
                    # 检查是否有bytes类型的数据
                    sample_value = df_cleaned[col].dropna().iloc[0] if not df_cleaned[col].dropna().empty else None
                    if isinstance(sample_value, bytes):
                        df_cleaned[col] = df_cleaned[col].apply(
                            lambda x: x.decode('utf-8', errors='ignore') if isinstance(x, bytes) else x
                        )
                
                # 转换为string类型
                df_cleaned[col] = df_cleaned[col].astype('string')
                # print(f"  {col}列已转换为string")
            except Exception as e:
                print(f"  警告: {col}列转换失败: {e}")
    
    filter_stats["final_rows"] = len(df_cleaned)
    return df_cleaned, filter_stats

def convert_sas_to_parquet(sas_file_path, output_dir, reference_file_path, read_chunk_size=50000, target_rows_per_file=5000, resume=True):
    """
    将SAS7BDAT文件转换为多个Parquet文件，根据参考文件过滤user_id
    累积过滤后的数据，每5000条保存一个文件
    支持断点续传
    
    参数:
    - sas_file_path: SAS文件路径
    - output_dir: 输出目录
    - reference_file_path: 参考文件路径（包含需要保留的user_id）
    - read_chunk_size: 每次从SAS文件读取的行数
    - target_rows_per_file: 每个parquet文件的目标行数
    - resume: 是否从上次中断的位置继续处理
    """
    try:
        print(f"\n开始转换: {sas_file_path}")
        print(f"输出目录: {output_dir}")
        print(f"参考文件: {reference_file_path}")
        print(f"读取块大小: {read_chunk_size} 行")
        print(f"每个输出文件目标行数: {target_rows_per_file} 行")
        print(f"恢复模式: {'启用' if resume else '禁用'}")
        print(f"开始时间: {datetime.now()}")
        
        # 加载参考user_id
        reference_user_ids = load_reference_user_ids(reference_file_path)
        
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
                
                # 检查chunk_size是否变化
                saved_chunk_size = progress_data.get("chunk_size", read_chunk_size)
                if saved_chunk_size != read_chunk_size:
                    print(f"\n⚠️ 检测到chunk_size变化:")
                    print(f"  之前的chunk_size: {saved_chunk_size:,}")
                    print(f"  当前的chunk_size: {read_chunk_size:,}")
                    print(f"  需要重新计算跳过的分块数")
                    
                    # 根据总处理行数重新计算跳过的分块数
                    total_rows_processed = progress_data.get("total_rows_processed", 0)
                    if total_rows_processed > 0:
                        skip_chunks = total_rows_processed // read_chunk_size
                        # 重新计算chunk_counter
                        chunk_counter = skip_chunks
                        print(f"  根据总处理行数 {total_rows_processed:,} 重新计算:")
                        print(f"  新的跳过分块数: {skip_chunks}")
                    else:
                        skip_chunks = 0
                        chunk_counter = 0
                else:
                    chunk_counter = progress_data.get("chunk_counter", 0)
                    skip_chunks = chunk_counter
                
                file_counter = progress_data.get("file_counter", 1)
                total_rows_processed = progress_data.get("total_rows_processed", 0)
                total_filtered_rows = progress_data.get("total_filtered_rows", 0)
                accumulated_rows = progress_data.get("accumulated_rows", 0)
                filter_stats_list = progress_data.get("filter_statistics", [])
                accumulated_data = progress_data.get("accumulated_data", [])
                
                print(f"恢复状态:")
                print(f"  已处理分块数: {chunk_counter}")
                print(f"  总处理行数: {total_rows_processed:,}")
                print(f"  总过滤后行数: {total_filtered_rows:,}")
                print(f"  累积行数: {accumulated_rows}")
                print(f"  下一个文件编号: {file_counter}")
                print(f"  将跳过的分块数: {skip_chunks}")
                
                if accumulated_rows > 0:
                    print(f"  有未完成的累积数据: {accumulated_rows} 行")
        
        # 分块读取和处理
        print(f"\n开始分块读取和处理...")
        if skip_chunks > 0:
            print(f"将跳过前 {skip_chunks} 个分块")
        
        # 使用更小的chunk_size以避免内存问题
        reader_kwargs = {'format': 'sas7bdat', 'chunksize': read_chunk_size}
        current_chunk = 0
        consecutive_errors = 0
        max_consecutive_errors = 3
        
        try:
            # 创建SAS reader
            sas_reader = pd.read_sas(sas_file_path, **reader_kwargs)
            
            while True:
                try:
                    # 尝试读取下一个分块
                    chunk_df = next(sas_reader)
                    current_chunk += 1
                    consecutive_errors = 0  # 重置连续错误计数
                    
                    # 跳过已处理的分块
                    if current_chunk <= skip_chunks:
                        continue
                    
                    chunk_counter += 1
                    total_rows_processed += len(chunk_df)
                    
                    print(f"\n=== 处理分块 {chunk_counter} ===")
                    
                    # 清理数据类型并过滤user_id
                    chunk_df_cleaned, filter_stats = clean_data_types(chunk_df, chunk_counter, reference_user_ids)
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
                                output_file = os.path.join(output_dir, f"{base_name}_filtered_part_{file_counter:03d}.parquet")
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
                                output_file = os.path.join(output_dir, f"{base_name}_filtered_part_{file_counter:03d}.parquet")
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
                                 filter_stats_list, chunk_counter, accumulated_rows, accumulated_data, read_chunk_size)
                    
                    # 内存管理
                    del chunk_df
                    del chunk_df_cleaned
                    import gc
                    gc.collect()
                    
                    # 测试模式已关闭 - 处理所有数据
                    # if chunk_counter >= 5:  # 测试模式
                    #     print(f"\n*** 测试模式：处理前{chunk_counter}个分块后停止 ***")
                    #     break
                    
                except StopIteration:
                    # 正常结束文件读取
                    print(f"\n文件读取完成，总共处理了 {chunk_counter} 个分块")
                    break
                    
                except (ValueError, IndexError, MemoryError) as e:
                    consecutive_errors += 1
                    error_msg = str(e)
                    print(f"\n⚠️ 读取分块 {current_chunk} 时出错: {error_msg}")
                    
                    if consecutive_errors >= max_consecutive_errors:
                        print(f"❌ 连续 {max_consecutive_errors} 次读取错误，停止处理")
                        break
                    
                    # 如果是长度不匹配错误，尝试降低chunk_size
                    if "Length of values" in error_msg and "does not match length" in error_msg:
                        print(f"⚠️ 检测到长度不匹配错误，建议降低chunk_size参数")
                        print(f"当前chunk_size: {read_chunk_size}")
                        print(f"建议尝试: {read_chunk_size // 2} 或更小")
                    
                    print(f"跳过当前分块，继续处理下一个分块...")
                    continue
                    
                except Exception as e:
                    print(f"❌ 未知错误: {str(e)}")
                    consecutive_errors += 1
                    if consecutive_errors >= max_consecutive_errors:
                        print(f"❌ 连续 {max_consecutive_errors} 次未知错误，停止处理")
                        break
                    print(f"跳过当前分块，继续处理下一个分块...")
                    continue
                    
        except Exception as e:
            print(f"❌ 创建SAS reader失败: {str(e)}")
            raise
            
        finally:
            # 确保关闭reader
            try:
                if 'sas_reader' in locals():
                    sas_reader.close()
            except:
                pass
            
        # 处理剩余的累积数据
        if accumulated_rows > 0:
            combined_df = pd.concat(accumulated_data, ignore_index=True)
            output_file = os.path.join(output_dir, f"{base_name}_filtered_part_{file_counter:03d}_final.parquet")
            combined_df.to_parquet(output_file, index=False, engine='pyarrow', compression='snappy')
            
            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"✓ 已保存最终文件: {output_file}")
            print(f"  文件大小: {file_size_mb:.2f} MB, 行数: {len(combined_df):,}")
            
            # 清理临时文件
            temp_data_file = os.path.join(output_dir, "temp_accumulated_data.parquet")
            if os.path.exists(temp_data_file):
                os.remove(temp_data_file)
        
        # 计算总体过滤统计
        total_filter_rate = (total_filtered_rows/total_rows_processed*100) if total_rows_processed > 0 else 0
        
        print(f"\n=== 转换完成! ===")
        print(f"总共读取分块数: {chunk_counter}")
        print(f"总处理行数: {total_rows_processed:,}")
        print(f"总过滤后行数: {total_filtered_rows:,}")
        print(f"总体过滤率: {total_filter_rate:.2f}%")
        print(f"生成文件数: {file_counter - 1 + (1 if accumulated_rows > 0 else 0)}")
        print(f"参考user_id数量: {len(reference_user_ids):,}")
        print(f"结束时间: {datetime.now()}")
        
        # 生成过滤统计报告
        generate_filter_report(output_dir, filter_stats_list, total_rows_processed, total_filtered_rows, reference_user_ids)
        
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

def generate_filter_report(output_dir, filter_stats_list, total_rows_processed, total_filtered_rows, reference_user_ids):
    """生成过滤统计报告"""
    report_file = os.path.join(output_dir, "filter_report.txt")
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"User ID 过滤统计报告\n")
        f.write(f"=" * 50 + "\n\n")
        f.write(f"生成时间: {datetime.now()}\n\n")
        
        f.write(f"总体统计:\n")
        f.write(f"- 参考user_id数量: {len(reference_user_ids):,}\n")
        f.write(f"- 总处理行数: {total_rows_processed:,}\n")
        f.write(f"- 总过滤后行数: {total_filtered_rows:,}\n")
        f.write(f"- 总体过滤率: {(total_filtered_rows/total_rows_processed*100):.2f}%\n\n")
        
        f.write(f"分块过滤统计:\n")
        for stats in filter_stats_list:
            chunk_num = stats["chunk_number"]
            original = stats["original_rows"]
            final = stats["final_rows"]
            filter_rate = stats.get("filter_rate", 0)
            f.write(f"- 分块{chunk_num}: {original:,} -> {final:,} 行 (保留率: {filter_rate:.2f}%)\n")
    
    print(f"过滤统计报告已保存: {report_file}")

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

def preview_parquet_files(output_dir):
    """
    预览生成的Parquet文件
    """
    print(f"\n预览生成的Parquet文件:")
    parquet_files = [f for f in os.listdir(output_dir) if f.endswith('.parquet') and 'filtered' in f]
    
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
        
        print(f"\nuser_id统计:")
        print(f"  唯一user_id数量: {df['user_id'].nunique()}")
        print(f"  user_id范围: {df['user_id'].min()} - {df['user_id'].max()}")
    else:
        print("未找到过滤后的Parquet文件")

if __name__ == "__main__":
    # 配置参数
    sas_file_path = "/mnt/nas/HagyeongChun/AI Talent/LinkedIn/individual_user_education.sas7bdat"
    output_dir = "./individual_user_education_singapore_filtered_output"
    reference_file_path = "/home/jiwooshim/Projects/AI_talent/parquet_output_5k_singapore/individual_user_positions_singapore_2015_2025.parquet"
    read_chunk_size = 100000   # 降低每次从SAS文件读取的行数到10万行
    target_rows_per_file = 50000  # 每个输出文件包含5万行有效数据
    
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
            reference_file_path=reference_file_path,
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
            reference_file_path=reference_file_path,
            read_chunk_size=read_chunk_size,
            target_rows_per_file=target_rows_per_file,
            resume=False
        )
    else:
        # 默认：继续之前的处理
        convert_sas_to_parquet(
            sas_file_path=sas_file_path,
            output_dir=output_dir,
            reference_file_path=reference_file_path,
            read_chunk_size=read_chunk_size,
            target_rows_per_file=target_rows_per_file,
            resume=True
        )
    
    # 预览功能已关闭
    preview_parquet_files(output_dir)
    
    print("处理完成!") 