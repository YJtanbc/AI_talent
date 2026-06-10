import pandas as pd
import pyreadstat
from datetime import datetime
import numpy as np

def preview_data_format(file_path, file_type='sas', preview_rows=10, chunk_size=5000):
    """
    通用数据格式预览方法
    
    参数:
    - file_path: 文件路径
    - file_type: 文件类型 ('sas', 'csv', 'parquet', 'excel')
    - preview_rows: 预览行数
    - chunk_size: 分块大小（仅用于大文件）
    """
    try:
        print(f"\n{'='*50}")
        print(f"数据文件预览分析")
        print(f"{'='*50}")
        print(f"文件路径: {file_path}")
        print(f"分析时间: {datetime.now()}")
        
        # 根据文件类型读取数据
        if file_type == 'sas':
            df = _read_sas_file(file_path, preview_rows)
        elif file_type == 'csv':
            df = pd.read_csv(file_path, nrows=preview_rows)
        elif file_type == 'parquet':
            df = pd.read_parquet(file_path).head(preview_rows)
        elif file_type == 'excel':
            df = pd.read_excel(file_path, nrows=preview_rows)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")
        
        if df is None or df.empty:
            print("无法读取数据或数据为空")
            return None
        
        # 1. 基本信息
        _print_basic_info(df)
        
        # 2. 数据类型分析
        _print_data_types(df)
        
        # 3. 数据预览
        _print_data_preview(df, preview_rows)
        
        # 4. 缺失值分析
        _print_missing_values(df)
        
        # 5. 数值型数据统计
        _print_numeric_stats(df)
        
        # 6. 字符型数据分析
        _print_categorical_stats(df)
        
        # 7. 数据质量检查
        _print_data_quality(df)
        
        # 8. 数据类型转换建议
        _print_conversion_suggestions(df)
        
        return df
        
    except Exception as e:
        print(f"❌ 预览数据时出错: {str(e)}")
        return None

def _read_sas_file(file_path, preview_rows):
    """读取SAS文件"""
    try:
        # 使用pyreadstat读取，保留原始格式
        df, meta = pyreadstat.read_sas7bdat(file_path, row_limit=preview_rows)
        
        # 打印SAS元数据
        print(f"\n📊 SAS文件元数据:")
        if meta.column_labels:
            for i, col in enumerate(meta.column_names):
                label = meta.column_labels[i] if i < len(meta.column_labels) else "无标签"
                print(f"  {col}: {label}")
        
        return df
    except Exception as e:
        print(f"❌ 读取SAS文件失败: {str(e)}")
        return None

def _print_basic_info(df):
    """打印基本信息"""
    print(f"\n📋 基本信息:")
    print(f"  数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"  内存使用: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    print(f"  列名: {list(df.columns)}")

def _print_data_types(df):
    """打印数据类型"""
    print(f"\n🔢 数据类型分析:")
    type_counts = df.dtypes.value_counts()
    for dtype, count in type_counts.items():
        print(f"  {dtype}: {count} 列")
    
    print(f"\n  详细数据类型:")
    for col, dtype in df.dtypes.items():
        unique_count = df[col].nunique()
        print(f"    {col}: {dtype} (唯一值: {unique_count})")

def _print_data_preview(df, preview_rows):
    """打印数据预览"""
    print(f"\n👀 数据预览 (前{min(preview_rows, len(df))}行):")
    # 设置显示选项
    with pd.option_context('display.max_columns', None, 
                          'display.width', None,
                          'display.float_format', '{:.2f}'.format):
        print(df.head(preview_rows))

def _print_missing_values(df):
    """打印缺失值分析"""
    print(f"\n❓ 缺失值分析:")
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    
    has_missing = False
    for col in df.columns:
        if missing_data[col] > 0:
            has_missing = True
            print(f"  {col}: {missing_data[col]} 个 ({missing_percent[col]:.1f}%)")
    
    if not has_missing:
        print("  ✅ 没有发现缺失值")

def _print_numeric_stats(df):
    """打印数值型数据统计"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(f"\n📊 数值型数据统计:")
        with pd.option_context('display.float_format', '{:.2f}'.format):
            print(df[numeric_cols].describe())

def _print_categorical_stats(df):
    """打印分类型数据统计"""
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        print(f"\n📝 分类型数据分析:")
        for col in categorical_cols:
            unique_count = df[col].nunique()
            most_frequent = df[col].mode().iloc[0] if not df[col].mode().empty else "无"
            print(f"  {col}: {unique_count} 个唯一值, 最频繁值: {most_frequent}")

def _print_data_quality(df):
    """打印数据质量检查"""
    print(f"\n🔍 数据质量检查:")
    
    # 检查重复行
    duplicate_rows = df.duplicated().sum()
    print(f"  重复行数: {duplicate_rows}")
    
    # 检查数值异常
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].dtype == 'float64':
            # 检查是否有无穷大值
            inf_count = np.isinf(df[col]).sum()
            if inf_count > 0:
                print(f"  {col}: 包含 {inf_count} 个无穷大值")
        
        # 检查是否所有浮点数都是整数
        if df[col].dtype == 'float64':
            non_null_vals = df[col].dropna()
            if len(non_null_vals) > 0:
                is_all_int = all(val == int(val) for val in non_null_vals if pd.notna(val))
                if is_all_int:
                    print(f"  {col}: 所有值都是整数 (建议转换为int类型)")

def _print_conversion_suggestions(df):
    """打印数据类型转换建议"""
    print(f"\n💡 数据类型转换建议:")
    
    suggestions = []
    
    for col in df.columns:
        dtype = df[col].dtype
        
        # 浮点数转整数建议
        if dtype == 'float64':
            non_null_vals = df[col].dropna()
            if len(non_null_vals) > 0:
                is_all_int = all(val == int(val) for val in non_null_vals if pd.notna(val))
                if is_all_int:
                    suggestions.append(f"  {col}: float64 → int64")
        
        # 大数值建议转字符串
        if dtype in ['float64', 'int64']:
            max_val = df[col].abs().max()
            if max_val > 1e10:  # 大于100亿
                suggestions.append(f"  {col}: {dtype} → string (数值过大，建议用字符串存储)")
        
        # 对象类型优化建议
        if dtype == 'object':
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.5:  # 唯一值比例小于50%
                suggestions.append(f"  {col}: object → category (可节省内存)")
    
    if suggestions:
        for suggestion in suggestions:
            print(suggestion)
    else:
        print("  当前数据类型已经比较合适")

# 示例转换函数
def convert_data_types(df):
    """
    根据分析结果转换数据类型
    """
    df_converted = df.copy()
    
    # 示例转换代码
    for col in df_converted.columns:
        if df_converted[col].dtype == 'float64':
            # 检查是否可以转换为整数
            non_null_vals = df_converted[col].dropna()
            if len(non_null_vals) > 0:
                is_all_int = all(val == int(val) for val in non_null_vals if pd.notna(val))
                if is_all_int:
                    df_converted[col] = df_converted[col].astype('Int64')  # 可空整数类型
    
    return df_converted

def find_user_data(file_path, user_id, file_type='sas', preview_rows=100000):
    """
    在大量数据中查找特定用户ID的数据
    
    参数:
    - file_path: 文件路径
    - user_id: 要查找的用户ID
    - file_type: 文件类型 ('sas', 'csv', 'parquet', 'excel')
    - preview_rows: 预览行数（默认100000）
    """
    try:
        print(f"\n{'='*60}")
        print(f"查找特定用户数据")
        print(f"{'='*60}")
        print(f"文件路径: {file_path}")
        print(f"目标用户ID: {user_id}")
        print(f"搜索范围: 前{preview_rows}行")
        print(f"分析时间: {datetime.now()}")
        
        # 根据文件类型读取数据
        if file_type == 'sas':
            df = _read_sas_file_large(file_path, preview_rows)
        elif file_type == 'csv':
            df = pd.read_csv(file_path, nrows=preview_rows)
        elif file_type == 'parquet':
            df = pd.read_parquet(file_path).head(preview_rows)
        elif file_type == 'excel':
            df = pd.read_excel(file_path, nrows=preview_rows)
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")
        
        if df is None or df.empty:
            print("❌ 无法读取数据或数据为空")
            return None
        
        print(f"\n📋 数据集基本信息:")
        print(f"  总行数: {df.shape[0]}")
        print(f"  总列数: {df.shape[1]}")
        print(f"  列名: {list(df.columns)}")
        
        # 自动检测可能的用户ID列
        user_id_columns = []
        for col in df.columns:
            col_lower = col.lower()
            if 'user_id' in col_lower or 'userid' in col_lower or 'user' in col_lower:
                user_id_columns.append(col)
        
        if not user_id_columns:
            print("⚠️  未找到明显的用户ID列，尝试在所有列中搜索...")
            user_id_columns = df.columns.tolist()
        else:
            print(f"🔍 检测到可能的用户ID列: {user_id_columns}")
        
        # 搜索目标用户ID
        found_data = pd.DataFrame()
        search_columns = []
        
        for col in user_id_columns:
            # 尝试不同的数据类型匹配
            try:
                # 直接匹配
                mask1 = df[col] == user_id
                
                # 字符串匹配
                mask2 = df[col].astype(str) == str(user_id)
                
                # 数值匹配（如果可能）
                mask3 = pd.Series([False] * len(df))
                try:
                    mask3 = pd.to_numeric(df[col], errors='coerce') == float(user_id)
                except:
                    pass
                
                # 合并所有匹配结果
                combined_mask = mask1 | mask2 | mask3
                matches = df[combined_mask]
                
                if not matches.empty:
                    found_data = pd.concat([found_data, matches], ignore_index=True)
                    search_columns.append(col)
                    print(f"✅ 在列 '{col}' 中找到 {len(matches)} 条匹配记录")
                    
            except Exception as e:
                print(f"⚠️  在列 '{col}' 中搜索时出错: {str(e)}")
                continue
        
        # 去重
        if not found_data.empty:
            original_count = len(found_data)
            found_data = found_data.drop_duplicates()
            final_count = len(found_data)
            
            print(f"\n🎯 搜索结果:")
            print(f"  找到匹配记录: {original_count} 条")
            print(f"  去重后记录: {final_count} 条")
            print(f"  匹配的列: {search_columns}")
            
            print(f"\n📄 用户 {user_id} 的详细数据:")
            print("-" * 60)
            
            # 设置显示选项以完整显示数据
            with pd.option_context('display.max_columns', None, 
                                  'display.width', None,
                                  'display.max_colwidth', 50,
                                  'display.float_format', '{:.2f}'.format):
                for idx, row in found_data.iterrows():
                    print(f"\n记录 {idx + 1}:")
                    for col, value in row.items():
                        print(f"  {col}: {value}")
                    print("-" * 40)
            
            return found_data
        else:
            print(f"\n❌ 未找到用户ID为 {user_id} 的数据")
            print("💡 建议:")
            print("  1. 检查用户ID是否正确")
            print("  2. 尝试增加搜索范围（增加preview_rows参数）")
            print("  3. 检查数据中实际存在的用户ID格式")
            
            # 显示一些样本用户ID供参考
            print(f"\n📝 数据中的样本用户ID（用于参考）:")
            for col in user_id_columns[:3]:  # 只显示前3列
                try:
                    sample_ids = df[col].dropna().unique()[:10]
                    print(f"  {col}: {sample_ids}")
                except:
                    pass
            
            return None
            
    except Exception as e:
        print(f"❌ 查找用户数据时出错: {str(e)}")
        return None

def _read_sas_file_large(file_path, preview_rows):
    """读取大量SAS文件数据"""
    try:
        print(f"📖 正在读取前{preview_rows}行数据，这可能需要一些时间...")
        df, meta = pyreadstat.read_sas7bdat(file_path, row_limit=preview_rows)
        
        print(f"✅ 成功读取 {len(df)} 行数据")
        
        # 打印SAS元数据
        if meta.column_labels:
            print(f"\n📊 SAS文件列信息:")
            for i, col in enumerate(meta.column_names):
                label = meta.column_labels[i] if i < len(meta.column_labels) else "无标签"
                print(f"  {col}: {label}")
        
        return df
    except Exception as e:
        print(f"❌ 读取大量SAS文件失败: {str(e)}")
        return None

# 使用示例
if __name__ == "__main__":
    # 原有的数据预览功能
    file_path = "/mnt/nas/HagyeongChun/AI Talent/LinkedIn/individual_positions.sas7bdat"
    
    # 选择功能
    print("请选择功能:")
    print("1. 基本数据预览（10行）")
    print("2. 查找特定用户数据（前100000行）")
    
    choice = input("请输入选择 (1 或 2): ").strip()
    
    if choice == "1":
        # 基本预览
        df = preview_data_format(file_path, file_type='sas', preview_rows=10)
        if df is not None:
            df_converted = convert_data_types(df)
            print("\n🔄 数据类型转换完成")
            print(df_converted.dtypes)
    
    elif choice == "2":
        # 查找特定用户
        target_user_id = 1003487
        user_data = find_user_data(file_path, target_user_id, file_type='sas', preview_rows=100000)
        
        if user_data is not None:
            print(f"\n💾 是否保存查找结果到文件? (y/n)")
            save_choice = input().strip().lower()
            if save_choice == 'y':
                output_file = f"user_{target_user_id}_data.csv"
                user_data.to_csv(output_file, index=False, encoding='utf-8')
                print(f"✅ 结果已保存到: {output_file}")
    
    else:
        print("❌ 无效选择") 