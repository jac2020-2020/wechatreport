# -*- coding: utf-8 -*-
import os
import pandas as pd
import re
import jieba
import jieba.analyse
from collections import Counter
from pyecharts.charts import Bar, Pie, WordCloud, Page, Radar
from pyecharts import options as opts

BASE_DIR = r"d:\!!产品分析\微信小程序\竞品门类分析"
CSV_PATH = os.path.join(BASE_DIR, "合并_全部小程序列表.csv")

# 独立开发者特征词
INDIE_WORDS = ['个人', '独立', '小而美', '一个人', '练手', '业余', 'side project', '自研', '微', '我的', '开源', '初创']
NON_INDIE_WORDS = ['公司', '官方', '集团', '企业', '平台', '科技', '股份']

# 焦虑/吸睛/奇葩 关键词 (供社媒素材挖掘)
EMOTION_WORDS = ['搞笑', '奇葩', '救命', '死', '惨', '笑死', '卧槽', '绝了', '神器', '震惊', '逆天', '焦虑', '脱单', '搞钱', '搞事', '摸鱼', '打工人', '牛马', '社畜', '卷', '内卷', '躺平', '防坑', '避雷', '相亲', '暴富', '白嫖']

def load_data():
    df = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
    df['描述'] = df['描述'].fillna('')
    df['标签'] = df['标签'].fillna('')
    df['名称'] = df['名称'].astype(str).str.strip()
    return df

def is_indie(row):
    text = str(row['名称']) + " " + str(row['描述'])
    
    # 排除明显是大公司的
    for nw in NON_INDIE_WORDS:
        if nw in text:
            return False
            
    # 包含独立开发者特征词
    for w in INDIE_WORDS:
        if w in text:
            return True
            
    # 描述特别短、口语化，且没有大公司特征，推测为独立或小团队
    desc_len = len(str(row['描述']))
    if 0 < desc_len < 20:
        return True
    return False

def count_exclamation(text):
    return text.count('！') + text.count('!') + text.count('？') + text.count('?')

def determine_emotion_type(text):
    anxiety_words = ['焦虑', '卷', '内卷', '打工人', '牛马', '社畜', '搞钱', '暴富', '脱单', '相亲']
    funny_words = ['搞笑', '奇葩', '笑死', '卧槽', '绝了', '摸鱼', '躺平', '白嫖']
    utility_words = ['救命', '神器', '震惊', '逆天', '防坑', '避雷']
    
    if any(w in text for w in anxiety_words):
        return "贩卖焦虑 / 痛点放大"
    elif any(w in text for w in funny_words):
        return "玩梗搞笑 / 情绪价值"
    elif any(w in text for w in utility_words):
        return "夸张猎奇 / 神器包装"
    else:
        return "高情绪浓度"

def extract_sub_tracks(group_df, top_n=10):
    """提取细分赛道并计算每个赛道的产品数和独立开发数"""
    texts = group_df['描述'].tolist()
    
    # 提取高频关键词作为赛道
    jieba.analyse.set_stop_words(os.path.join(BASE_DIR, 'stopwords.txt')) if os.path.exists(os.path.join(BASE_DIR, 'stopwords.txt')) else None
    
    # 针对不同门类，加入一些屏蔽词，避免提取出太虚的词
    stop_words = set(['小程序', '平台', '提供', '服务', '专业', '用户', '解决', '帮助', '支持', '功能', '打造'])
    
    track_counts = Counter()
    track_indie_counts = Counter()
    
    for _, row in group_df.iterrows():
        desc = str(row['描述'])
        if len(desc) < 2: continue
        
        words = jieba.analyse.extract_tags(desc, topK=5)
        words = [w for w in words if w not in stop_words and len(w) > 1]
        
        if not words: continue
        
        # 将最重要的词作为赛道
        main_track = words[0]
        track_counts[main_track] += 1
        if row['is_indie']:
            track_indie_counts[main_track] += 1
            
    top_tracks = track_counts.most_common(top_n)
    total_in_cat = len(group_df)
    
    results = []
    for track, count in top_tracks:
        if count <= 1: continue # 过滤掉极少出现的赛道
        indie_count = track_indie_counts.get(track, 0)
        percentage = f"{(count / total_in_cat * 100):.1f}%"
        results.append({
            '细分赛道关键词': track,
            '产品数量': count,
            '赛道拥挤度占比': percentage,
            '独立开发产品数': indie_count
        })
    return pd.DataFrame(results)

def extract_top_tags(group_df, top_n=10):
    tags = group_df[group_df['标签'] != '']['标签'].tolist()
    if not tags:
        return pd.DataFrame(columns=['排名', '标签名称', '产品数量', '占比'])
        
    counts = Counter(tags).most_common(top_n)
    total_tags = len(tags)
    
    results = []
    for i, (tag, count) in enumerate(counts):
        results.append({
            '排名': i + 1,
            '标签名称': tag,
            '产品数量': count,
            '占比': f"{(count / total_tags * 100):.1f}%"
        })
    return pd.DataFrame(results)

def get_indie_examples(group_df, top_n=10):
    indie_df = group_df[group_df['is_indie'] == True]
    # 挑选描述长度适中的作为案例，太短没意义，太长可能不是独立开发
    valid_indie = indie_df[(indie_df['描述'].str.len() > 5) & (indie_df['描述'].str.len() < 50)]
    
    # 随机采样或取前几个
    if len(valid_indie) > top_n:
        sampled = valid_indie.sample(top_n, random_state=42)
    else:
        sampled = valid_indie
        
    return sampled[['名称', '描述', '标签']]

def get_emotion_descriptions(group_df, top_n=10):
    group_df = group_df.copy()
    group_df['emotion_score'] = group_df['描述'].apply(lambda x: sum([2 for w in EMOTION_WORDS if w in x]) + count_exclamation(x))
    
    bizarre_df = group_df[(group_df['描述'].str.len() > 5) & (group_df['emotion_score'] > 0)]
    bizarre_df = bizarre_df.sort_values(by='emotion_score', ascending=False).head(top_n)
    
    if len(bizarre_df) == 0:
        # 如果没有高情绪词的，就挑带有问号叹号的
        bizarre_df = group_df[group_df['描述'].str.contains(r'[！？!?]', na=False)].head(top_n)
    
    bizarre_df['情绪分类/推测'] = bizarre_df['描述'].apply(determine_emotion_type)
    
    return bizarre_df[['名称', '描述', '情绪分类/推测']]

def generate_global_stats(df):
    stats = []
    for cat, group in df.groupby('大类'):
        total_count = len(group)
        indie_count = group['is_indie'].sum()
        indie_ratio = indie_count / total_count if total_count > 0 else 0
        
        stats.append({
            '大类': cat,
            '总数量': total_count,
            '独立开发产品数': indie_count,
            '独立开发占比(%)': round(indie_ratio * 100, 2),
        })
    return pd.DataFrame(stats).sort_values(by='总数量', ascending=False)

def build_category_html(cat, group_df):
    """为单个门类构建深度分析HTML区块"""
    
    # 1. 细分赛道表
    tracks_df = extract_sub_tracks(group_df, top_n=8)
    tracks_html = tracks_df.to_html(index=False, classes='table table-sm table-bordered table-hover') if not tracks_df.empty else "<p>数据不足，无法提取细分赛道。</p>"
    
    # 2. 标签分布表
    tags_df = extract_top_tags(group_df, top_n=8)
    tags_html = tags_df.to_html(index=False, classes='table table-sm table-bordered table-hover') if not tags_df.empty else "<p>无标签数据。</p>"
    
    # 3. 独立开发案例表
    indie_df = get_indie_examples(group_df, top_n=8)
    # 修改列名以便展示
    if not indie_df.empty:
        indie_df.columns = ['小程序名称', '切入点 / 一句话定位', '所属标签']
    indie_html = indie_df.to_html(index=False, classes='table table-sm table-striped') if not indie_df.empty else "<p>未发现典型独立开发案例。</p>"
    
    # 4. 情绪文案表
    emo_df = get_emotion_descriptions(group_df, top_n=6)
    if not emo_df.empty:
        emo_df.columns = ['小程序名称', '吸睛/奇葩文案原文', '情绪标签 / 心理洞察']
    emo_html = emo_df.to_html(index=False, classes='table table-sm table-striped border-danger') if not emo_df.empty else "<p>该门类画风相对克制，未发现高度情绪化文案。</p>"

    # 构建区块HTML
    html = f"""
    <div class="category-section" id="cat-{cat}">
        <h2 class="cat-title">📂 门类深度分析：{cat}</h2>
        <div class="row">
            <div class="col-md-6 mb-4">
                <div class="card h-100 shadow-sm border-primary">
                    <div class="card-header bg-primary text-white font-weight-bold">
                        🔍 细分赛道拥挤度 (红海/蓝海雷达)
                    </div>
                    <div class="card-body">
                        <p class="text-muted small">提取高频业务场景，识别热门竞争区与冷门潜力区。</p>
                        <div class="table-responsive">{tracks_html}</div>
                    </div>
                </div>
            </div>
            
            <div class="col-md-6 mb-4">
                <div class="card h-100 shadow-sm border-info">
                    <div class="card-header bg-info text-white font-weight-bold">
                        🏷️ 高频标签十字路口
                    </div>
                    <div class="card-body">
                        <p class="text-muted small">官方标签分布，洞察该门类的主流定位与跨界打法。</p>
                        <div class="table-responsive">{tags_html}</div>
                    </div>
                </div>
            </div>
            
            <div class="col-md-12 mb-4">
                <div class="card shadow-sm border-success">
                    <div class="card-header bg-success text-white font-weight-bold">
                        💡 独立开发者突围案例库
                    </div>
                    <div class="card-body">
                        <p class="text-muted small">排除大厂和企业矩阵，精选疑似个人开发者的切入点和“小而美”定位，直接抄作业。</p>
                        <div class="table-responsive">{indie_html}</div>
                    </div>
                </div>
            </div>
            
            <div class="col-md-12 mb-4">
                <div class="card shadow-sm border-danger">
                    <div class="card-header bg-danger text-white font-weight-bold">
                        🔥 流量密码与奇葩文案大赏 (社媒素材)
                    </div>
                    <div class="card-body">
                        <p class="text-muted small">门类内情绪浓度最高、最会“整活”的文案，直接提炼为小红书/抖音吐槽盘点素材。</p>
                        <div class="table-responsive">{emo_html}</div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """
    return html

def generate_html_report():
    df = load_data()
    df['is_indie'] = df.apply(is_indie, axis=1)
    
    # 1. 全局统计
    global_stats_df = generate_global_stats(df)
    global_html = global_stats_df.to_html(index=False, classes='table table-dark table-striped table-hover text-center')
    
    # 2. 生成导航栏和各个门类的深度分析区块
    nav_links = ""
    categories_html = ""
    
    # 按数据量从大到小排序渲染门类
    sorted_cats = global_stats_df['大类'].tolist()
    
    for cat in sorted_cats:
        nav_links += f'<li class="nav-item"><a class="nav-link" href="#cat-{cat}">{cat}</a></li>'
        group_df = df[df['大类'] == cat]
        categories_html += build_category_html(cat, group_df)

    # 3. 组装整体 HTML
    final_html = f"""
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="utf-8">
        <title>竞品小程序多门类深度挖掘报告</title>
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
        <style>
            body {{ background-color: #f0f2f5; font-family: 'Microsoft YaHei', -apple-system, sans-serif; }}
            .sidebar {{ position: fixed; top: 0; bottom: 0; left: 0; z-index: 100; padding: 48px 0 0; box-shadow: inset -1px 0 0 rgba(0, 0, 0, .1); background-color: #fff; width: 200px; }}
            .sidebar .nav-link {{ font-weight: 500; color: #333; padding: 10px 20px; }}
            .sidebar .nav-link:hover {{ color: #007bff; background-color: #e9ecef; }}
            .main-content {{ margin-left: 200px; padding: 40px; }}
            .header-banner {{ background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white; padding: 40px; border-radius: 10px; margin-bottom: 40px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }}
            .category-section {{ background: #fff; padding: 30px; border-radius: 10px; margin-bottom: 50px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }}
            .cat-title {{ border-bottom: 3px solid #007bff; padding-bottom: 10px; margin-bottom: 30px; color: #2c3e50; font-weight: bold; }}
            table th {{ background-color: #f8f9fa !important; }}
        </style>
    </head>
    <body>
        
        <!-- 左侧导航 -->
        <nav class="sidebar">
            <div class="position-sticky">
                <h5 class="px-3 text-muted">门类导航</h5>
                <ul class="nav flex-column">
                    <li class="nav-item"><a class="nav-link text-primary font-weight-bold" href="#global-overview">🌐 全局数据总览</a></li>
                    {nav_links}
                </ul>
            </div>
        </nav>

        <!-- 右侧主内容 -->
        <main class="main-content">
            
            <div class="header-banner">
                <h1 class="display-5 fw-bold">🚀 竞品小程序深度挖掘报告</h1>
                <p class="lead">致独立开发者与内容创作者：精准定位赛道机会，提取现象级流量密码。</p>
            </div>
            
            <div class="category-section" id="global-overview">
                <h2 class="cat-title">🌐 全局数据总览：寻找长尾机会</h2>
                <p class="text-muted">独立开发占比越高的门类，对个人开发者越友好；总数量决定了赛道的基本盘。</p>
                <div class="table-responsive">
                    {global_html}
                </div>
            </div>
            
            <!-- 动态生成各门类区块 -->
            {categories_html}
            
            <footer class="text-center mt-5 mb-4 text-muted">
                <p>Generated by Python Analysis Pipeline | AI-Assisted Deep Market Research</p>
            </footer>
            
        </main>
    </body>
    </html>
    """
    
    out_path = os.path.join(BASE_DIR, "竞品深度挖掘与选品报告_按门类.html")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(final_html)
    
    print(f"深度报告已生成: {out_path}")

if __name__ == "__main__":
    generate_html_report()
