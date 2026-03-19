# -*- coding: utf-8 -*-
import os
import glob
import pandas as pd # type: ignore

def merge_csvs():
    base_dir = r"d:\!!产品分析\微信小程序\竞品门类分析"
    csv_files = glob.glob(os.path.join(base_dir, "*", "*_小程序列表.csv"))
    
    all_dfs = []
    for f in csv_files:
        # 获取门类名称，通常等于父文件夹名
        category = os.path.basename(os.path.dirname(f))
        try:
            df = pd.read_csv(f, encoding='utf-8-sig')
            df['大类'] = category
            all_dfs.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    if not all_dfs:
        print("未找到任何数据")
        return None
        
    merged_df = pd.concat(all_dfs, ignore_index=True)
    
    # 清洗：去重
    merged_df.drop_duplicates(subset=['名称', '大类'], inplace=True)
    
    # 空值填充
    merged_df['描述'] = merged_df['描述'].fillna('')
    merged_df['标签'] = merged_df['标签'].fillna('')
    
    # 输出合并后的文件
    output_csv = os.path.join(base_dir, "合并_全部小程序列表.csv")
    output_excel = os.path.join(base_dir, "合并_全部小程序列表.xlsx")
    
    merged_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    merged_df.to_excel(output_excel, index=False)
    
    print(f"合并完成，共 {len(merged_df)} 条数据。")
    print(merged_df['大类'].value_counts())
    
    return merged_df

if __name__ == "__main__":
    merge_csvs()
