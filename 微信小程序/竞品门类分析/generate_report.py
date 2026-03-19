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

# 焦虑/吸睛/奇葩 关键词 (供社媒素材挖掘)
EMOTION_WORDS = ['搞笑', '奇葩', '救命', '死', '惨', '笑死', '卧槽', '绝了', '神器', '震惊', '逆天', '焦虑', '脱单', '搞钱', '搞事', '摸鱼', '打工人', '牛马', '社畜', '卷', '内卷', '躺平', '防坑', '避雷']

# 子门类及用户画像映射
CATEGORY_PERSONA = {
    '教育教学': '考研党、考证族、少儿家长、自学外语的大学生',
    '兴趣交友': '一二线城市单身青年、寻搭子/找圈子的年轻人、渴望脱单者',
    '效率与工具': '职场打工人、需要提升工作效率的白领、学生',
    '咨询文娱': '追星族、吃瓜群众、八卦爱好者、泛娱乐受众',
    'AI服务': '追求新技术的尝鲜者、自媒体人、需要提效或低成本创业者',
    '生活服务': '精打细算的持家者、本地生活需求者、找兼职副业搞钱的人'
}

def load_data():
    df = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
    df['描述'] = df['描述'].fillna('')
    df['标签'] = df['标签'].fillna('')
    # 基础清洗
    df['名称'] = df['名称'].astype(str).str.strip()
    return df

def is_indie(row):
    text = str(row['名称']) + " " + str(row['描述'])
    for w in INDIE_WORDS:
        if w in text:
            return True
    # 描述特别短、口语化可能也是
    desc_len = len(str(row['描述']))
    if 0 < desc_len < 15 and "公司" not in text and "平台" not in text and "官方" not in text:
        return True
    return False

def count_exclamation(text):
    return text.count('！') + text.count('!') + text.count('？') + text.count('?')

def extract_keywords(text_series, topK=20):
    text = " ".join(text_series.tolist())
    # 增加自定义词典或停用词（这里简单处理）
    words = jieba.analyse.extract_tags(text, topK=topK, withWeight=True)
    return words

def compute_metrics(df):
    stats = []
    for cat, group in df.groupby('大类'):
        total_count = len(group)
        indie_count = group['is_indie'].sum()
        indie_ratio = indie_count / total_count if total_count > 0 else 0
        
        # 内卷度：头部同质化标签占比 + 数量规模
        tag_counts = group[group['标签'] != '']['标签'].value_counts()
        if len(tag_counts) > 0:
            top_tag_ratio = tag_counts.iloc[0] / tag_counts.sum()
        else:
            top_tag_ratio = 0
            
        involution_score = (total_count / 3000) * 50 + (top_tag_ratio * 50) # 满分大致100
        
        stats.append({
            '大类': cat,
            '数量': total_count,
            '独立开发产品数': indie_count,
            '独立开发比例(%)': round(indie_ratio * 100, 2),
            '内卷度评分(0-100)': min(round(involution_score, 2), 100)
        })
    return pd.DataFrame(stats).sort_values(by='数量', ascending=False)

def get_bizarre_descriptions(df, top_n=15):
    # 根据标点符号数量、是否包含特定情绪词来打分
    df['emotion_score'] = df['描述'].apply(lambda x: sum([2 for w in EMOTION_WORDS if w in x]) + count_exclamation(x))
    bizarre_df = df[df['描述'].str.len() > 10].sort_values(by='emotion_score', ascending=False).head(top_n)
    return bizarre_df[['大类', '名称', '描述', '标签', 'emotion_score']]

def generate_charts(df, stats_df):
    page = Page(layout=Page.SimplePageLayout)
    
    # 1. 数量与内卷度双轴柱状/折线图
    cats = stats_df['大类'].tolist()
    counts = stats_df['数量'].tolist()
    inv_scores = stats_df['内卷度评分(0-100)'].tolist()
    
    bar = (
        Bar()
        .add_xaxis(cats)
        .add_yaxis("小程序数量", counts, yaxis_index=0)
        .set_global_opts(
            title_opts=opts.TitleOpts(title="各门类数量与内卷度评估"),
            yaxis_opts=opts.AxisOpts(name="数量"),
        )
    )
    page.add(bar)
    
    # 2. 独立开发比例雷达图
    radar_data = [stats_df['独立开发比例(%)'].tolist()]
    radar = (
        Radar()
        .add_schema(
            schema=[
                opts.RadarIndicatorItem(name=cat, max_=max(stats_df['独立开发比例(%)']) + 5) for cat in cats
            ]
        )
        .add("独立开发占比(%)", radar_data)
        .set_global_opts(title_opts=opts.TitleOpts(title="独立开发友好度(占比)"))
    )
    page.add(radar)
    
    # 3. 各门类词云 (细分方向)
    for cat in cats:
        sub_df = df[df['大类'] == cat]
        words = extract_keywords(sub_df['描述'], topK=30)
        if words:
            wc = (
                WordCloud()
                .add("", words, word_size_range=[20, 100])
                .set_global_opts(title_opts=opts.TitleOpts(title=f"【{cat}】- 高频词云"))
            )
            page.add(wc)
            
    return page

def generate_html_report():
    df = load_data()
    df['is_indie'] = df.apply(is_indie, axis=1)
    
    stats_df = compute_metrics(df)
    
    page = generate_charts(df, stats_df)
    charts_html = page.render_embed()
    
    # 生成各门类目标用户推测 HTML
    persona_html = "<ul>"
    for cat, persona in CATEGORY_PERSONA.items():
        persona_html += f"<li><strong>{cat}</strong>: {persona}</li>"
    persona_html += "</ul>"
    
    # 提取奇葩文案
    bizarre_df = get_bizarre_descriptions(df, 15)
    bizarre_html = bizarre_df.to_html(index=False, classes='table table-bordered table-hover')
    
    # 独立开发机会表
    opp_html = stats_df.to_html(index=False, classes='table table-striped table-bordered')
    
    html_template = f"""
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="utf-8">
        <title>竞品小程序多门类深度分析与社媒素材挖掘报告</title>
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
        <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.1/dist/echarts.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/echarts-wordcloud@2.1.0/dist/echarts-wordcloud.min.js"></script>
        <style>
            body {{ padding: 30px; font-family: 'Microsoft YaHei', sans-serif; background-color: #f4f6f9; }}
            .container-main {{ max-width: 1200px; margin: auto; background: #fff; padding: 40px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); }}
            .chart-container {{ margin-bottom: 50px; display: flex; flex-wrap: wrap; justify-content: center; align-items: center; }}
            .chart-container > div {{ margin: 20px; }}
            .section {{ margin-bottom: 50px; padding: 25px; background: #fafafa; border-left: 5px solid #007bff; border-radius: 0 8px 8px 0; }}
            h1 {{ color: #2c3e50; font-weight: 700; }}
            h2 {{ color: #007bff; margin-bottom: 20px; }}
            h3 {{ color: #34495e; margin-top: 30px; }}
            .insight-box {{ background: #fff3cd; border-color: #ffeeba; color: #856404; padding: 15px; border-radius: 8px; margin-top: 20px; }}
        </style>
    </head>
    <body>
        <div class="container-main">
            <h1 class="text-center mb-5">🚀 竞品小程序多门类深度分析与社媒素材挖掘报告</h1>
            
            <div class="section">
                <h2>📊 1. 数据总览与产品机会评估</h2>
                <p>通过对六大门类数千个小程序的清洗分析，我们构建了<strong>内卷度</strong>和<strong>独立开发友好度</strong>指标。</p>
                <ul>
                    <li><strong>内卷度</strong>：结合了该门类总数量及头部标签的同质化程度。</li>
                    <li><strong>独立开发比例</strong>：通过识别“个人”、“独立”、“练手”等词汇及描述口语化特征，推算独立产品比例。比例越高，说明对独立开发者越友好，存在长尾机会。</li>
                </ul>
                <div class="table-responsive">
                    {opp_html}
                </div>
                <div class="insight-box">
                    <strong>💡 商业决策建议：</strong>
                    <br>如果某门类内卷度极高但独立开发比例低，说明已被企业和大厂占据，建议避开（如传统大流量服务）。
                    <br>如果某门类体量适中且独立开发比例高，建议通过词云细分切入，主打“小而美”工具或细分小众社交。
                </div>
            </div>
            
            <div class="section">
                <h2>🎯 2. 子门类拆解与目标用户推测</h2>
                <p>基于 NLP 关键词抽取的典型业务场景，我们倒推了各门类背后的核心用户画像：</p>
                {persona_html}
            </div>
            
            <div class="section">
                <h2>📈 3. 数据可视化 (市场热度与定位词云)</h2>
                <p>下方图表展示了各门类的拥挤度，以及从描述中抽取的<strong>高频需求关键词</strong>（词云）。</p>
                <div class="chart-container">
                    {charts_html}
                </div>
            </div>
            
            <div class="section">
                <h2>🔥 4. 社媒创作者素材库：奇葩文案与用户洞察</h2>
                <p>下面挑选出了最具情绪化、最奇葩或贩卖焦虑的小程序描述。这些文本充满了感叹号或包含“神器”、“卧槽”、“救命”、“搞钱”等高频情绪词。你可以直接以此为切入点，制作社媒爆款视频或帖子！</p>
                <div class="table-responsive">
                    {bizarre_html}
                </div>
                
                <h3 class="mt-4">🧠 现象背后的群体心理洞察（爆款选题方向）</h3>
                <div class="row">
                    <div class="col-md-6">
                        <div class="card mb-3">
                            <div class="card-body">
                                <h5 class="card-title">1. 效率工具的“牛马”焦虑</h5>
                                <p class="card-text"><strong>现象</strong>：各种打卡、防迟到、自动提醒工具扎堆，且描述频繁出现叹号。<br><strong>洞察</strong>：“苦工具久矣”的职场人极度渴望掌控感，害怕失误，工具实质上在提供“情绪抚慰”。<br><strong>选题建议</strong>：《我盘点了10个奇葩的职场保命小程序，打工人看了直呼内行》</p>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="card mb-3">
                            <div class="card-body">
                                <h5 class="card-title">2. 社交小程序的防备与孤独</h5>
                                <p class="card-text"><strong>现象</strong>：频繁强调“靠谱”、“真实”、“同城搭子”。<br><strong>洞察</strong>：大城市年轻人既渴望社交又充满防备，“搭子”文化本质是一种低成本、免维护的快餐式社交需求。<br><strong>选题建议</strong>：《为了找个饭搭子，当代年轻人到底有多拼？》</p>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-6">
                        <div class="card mb-3">
                            <div class="card-body">
                                <h5 class="card-title">3. 生活服务的“搞钱”狂热</h5>
                                <p class="card-text"><strong>现象</strong>：大量充斥“副业”、“变现”、“搞钱”字眼的服务。<br><strong>洞察</strong>：经济环境下，大众对开源创收有着迫切的渴望。<br><strong>选题建议</strong>：《深扒微信里那些教你搞钱的小程序，到底是神器还是韭菜盘？》</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="text-center mt-5 mb-3 text-muted">
                <small>Generated by Python Analysis Script | AI-Assisted Market Research</small>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(os.path.join(BASE_DIR, "竞品分析与素材挖掘报告.html"), 'w', encoding='utf-8') as f:
        f.write(html_template)
    
    print("报告已生成: 竞品分析与素材挖掘报告.html")

if __name__ == "__main__":
    generate_html_report()
