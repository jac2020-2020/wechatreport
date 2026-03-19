# -*- coding: utf-8 -*-
import os
import pandas as pd
import re
import jieba
import jieba.analyse
from collections import Counter
from pyecharts.charts import Bar, Pie, WordCloud, Page, Radar, Tree, Scatter
from pyecharts import options as opts

BASE_DIR = r"d:\!!产品分析\微信小程序\竞品门类分析"
CSV_PATH = os.path.join(BASE_DIR, "合并_全部小程序列表.csv")

# 字典与特征词 (修正版)
INDIE_WORDS = ['个人开发', '独立开发', '个人作品', '个人项目', '练手', '业余时间', 'side project', '一个人做', '独立完成']
# 扩展巨头、知名AI大厂以及强企业属性的词
NON_INDIE_WORDS = [
    '公司', '官方', '集团', '企业', '平台', '科技', '股份', '全国', '生态', '大厂', 
    '腾讯', '阿里', '百度', '字节', '网易', '美团', '京东', '快手', '华为', 
    '中国', '国家', '政务', '银行', '政府', 
    '秘塔', '智谱', 'Kimi', '月之暗面', '百川', '元宝', '通义', '文心', '豆包', '商汤', '零一万物', '深度求索', 'MiniMax', '阶跃星辰', '讯飞'
]

# 颗粒度现象与洞察库 (用于替代肤浅的玩梗)
PHENOMENON_DICT = {
    '兴趣交友': [
        {'name': '婚恋相亲的高度阶层化与代际介入', 'keywords': ['相亲', '婚恋', '单身', '红娘', '985', '高学历', '体制内', '父母', '家长', '硕博', '海归'], 'insight': '婚恋市场早已不是泛泛的“交友”，而是极度细分的阶层匹配（限定985/体制内）甚至代际介入（专供父母帮找）。这反映了相亲市场的极度现实与焦虑。'},
        {'name': '“按需社交”的搭子文化', 'keywords': ['搭子', '剧本杀', '运动', '飞盘', '拼车', '同城', '找人', '周末', '户外'], 'insight': '年轻人拒绝沉重的长期社交关系，转向“按需社交”。只为特定活动找功能性陪伴，这背后是都市年轻人的孤独感与低社交能量。'}
    ],
    '教育教学': [
        {'name': '“终点是上岸”的考证考编狂热', 'keywords': ['考研', '考公', '考编', '公务员', '刷题', '题库', '真题', '上岸', '事业单位', '教资'], 'insight': '大量题库、真题和打卡小程序扎堆在考公考编领域，反映了极大的社会求稳心态和上岸焦虑，用户极其愿意为此类工具付费。'},
        {'name': '“既要又要”的少儿启蒙', 'keywords': ['少儿', '启蒙', '早教', '宝宝', '家长', '识字', '儿歌', '绘本', '拼音'], 'insight': '教育内卷严重下沉，但同时家长渴望通过数字化工具实现“甩手育儿”，催生了大量儿童自学与互动工具。'}
    ],
    '效率与工具': [
        {'name': '职场反内卷与职场生存法则', 'keywords': ['打卡', '考勤', '迟到', '水印', '摸鱼', '简历', '面试', '离职', '请假', '劳动法'], 'insight': '效率工具不仅仅是给老板用的，更是打工人的“防身利器”。做去水印、改简历、甚至防迟到提醒，精准切中职场痛点。'},
        {'name': '极致微小的单点需求', 'keywords': ['计算器', '计数器', '抽签', '起名', '排班', '倒计时', '尺子', '决定', '随机'], 'insight': '独立开发者最爱的领地，把生活中极小的痛点（如今天吃什么、排班、抽签）做成单点工具。不需要宏大叙事，只要切入足够准。'}
    ],
    '生活服务': [
        {'name': '下沉市场的“搞钱”与“省钱”刚需', 'keywords': ['搞钱', '副业', '兼职', '回收', '二手', '代驾', '跑腿', '悬赏', '省钱', '优惠'], 'insight': '经济大环境下，能帮人省钱或赚钱的下沉服务（如废品上门回收、兼职分发）异常活跃，用户对直接的经济利益最敏感。'},
        {'name': '本地生活的“脏活累活”精细化', 'keywords': ['家政', '维修', '开锁', '保洁', '洗车', '搬家', '上门', '通下水道'], 'insight': '重度依赖 LBS 的服务。虽然脏苦累，但由于刚需高频，依然有大量区域性独立玩家能活得很滋润。'}
    ],
    'AI服务': [
        {'name': 'AI能力的生活化与玄学化变现', 'keywords': ['文案', '起名', '算命', '绘画', '改写', '摘要', '写作', '头像', '解梦', '运势'], 'insight': '独立玩家不卷大模型，而是将 AI 包装成极具实用性或情绪价值的单点功能（如帮写小红书文案、AI玄学算命），直接向非技术人群变现。'}
    ],
    '咨询文娱': [
        {'name': '不确定时代的玄学与心理抚慰', 'keywords': ['算命', '塔罗', '星座', '八字', '心理', '测试', '运势', '解梦', '疗愈'], 'insight': '在环境不确定性增加时，用户更愿意为玄学和心理测试买单。看似是娱乐，实则是寻找确定性和情绪抚慰。'},
        {'name': '低门槛的粉丝经济与碎片化吃瓜', 'keywords': ['粉丝', '打榜', '爱豆', '剧集', '追剧', '壁纸', '表情包', '短剧', '吃瓜'], 'insight': '围绕饭圈、短剧的下沉流量池，内容极度碎片化，主要依靠广告流量变现。'}
    ]
}

# 独立开发切入指南 (赛道与策略)
INDIE_RECOMMENDATIONS = {
    '兴趣交友': [
        {'title': '“工具属性”大于“社交属性”的拼单/搭子', 'tags': ['搭子', '拼车', '找人', 'AA'], 'reason': '做泛社交必死，用户没有动力留在你的平台上聊天。但如果以“共同完成一件事/省钱”为目的，社交门槛会大幅降低。', 'strategy': '找极度细分的场景（如：仅限某商圈的打羽毛球搭子、某视频网站会员拼单）。不要做聊天室，做“需求发布与匹配”的布告栏，用完即走，靠极简体验取胜。'},
        {'title': '极度垂直的小众人群圈子', 'tags': ['小众爱好', 'MBTI', '特定职业', '同城宠物'], 'reason': '巨头无法为每一个几万人的小圈子定制功能。', 'strategy': '体验差异化。比如专为“I人”设计的低压力交友（每天只能匹配1人，不露脸），或者纯粹基于某款冷门游戏的组队。切入点越小越好。'}
    ],
    '教育教学': [
        {'title': '冷门考证/小众职业的专属刷题库', 'tags': ['冷门考证', '行业真题', '特定资格证', '打卡'], 'reason': '考研、国考等大赛道被粉笔、公考雷达等巨头把持，资源拼不过。但国内有成百上千种冷门资格证（如某种特种设备操作证、地方性编制考试），大厂看不上。', 'strategy': '深耕数据。只要你能搜集整理出最全的冷门题库，配上一个极简无广告的刷题UI，用户极具付费意愿（买断制或订阅制）。'},
        {'title': '辅助“甩手家长”的轻量化管理工具', 'tags': ['儿童计划', '积分奖励', '习惯养成'], 'reason': '做内容（儿歌、课程）成本太高，但做“管理工具”成本低。家长极度需要能帮他们“低成本管孩子”的工具。', 'strategy': '产品体验致胜。做精美的儿童行为积分卡、电子小红花。UI必须可爱，交互必须简单，方便家长快速打分，甚至能一键生成战报分享到朋友圈。'}
    ],
    '效率与工具': [
        {'title': '针对特定职业的“防身/提效”利器', 'tags': ['劳动法', '复杂排班', '特定计算', '工时记录'], 'reason': '通用日历、通用便签已经是红海。但护士的三班倒排班、外卖小哥的复杂薪资计算、打工人的精准打卡记录，缺乏好用的单点工具。', 'strategy': '找细分赛道。深入某一个特定职业的贴吧/群，弄懂他们每天都在算什么、愁什么，做一个一键计算/记录的工具。'},
        {'title': '情绪价值拉满的“无用”美学工具', 'tags': ['决定', '随机', '抽签', '白噪音', '倒计时'], 'reason': '现在的年轻人压力大，很多时候需要的不是效率，而是“帮我做决定”或者“让我喘口气”。', 'strategy': '纯靠视觉和交互体验打差异化。把“抛硬币”、“今天吃什么”做成极具设计感、带治愈动画和音效的微件，很容易在小红书上被自发传播。'}
    ],
    '生活服务': [
        {'title': '基于 LBS 的超垂直信息撮合', 'tags': ['小区互助', '附近闲置', '宠物找回', '特定同城信息'], 'reason': '58同城太杂太乱，闲鱼不够垂直。特定区域内的高频低客单价需求长期存在。', 'strategy': '前期必须靠人工运营冷启动，比如先只做你所在的那个大型社区。做“帮拿快递”、“顺手扔垃圾”、“小区内闲置交换”的极简信息流。'},
        {'title': '针对复杂规则的“精算师”工具', 'tags': ['省钱', '比价', '羊毛', '凑单计算'], 'reason': '电商平台的满减、不同平台的会员权益越来越复杂，用户算不清楚。', 'strategy': '算法与工具化。做一个“双11怎么买最便宜”计算器，或者“各家奶茶/咖啡会员卡哪家最划算”的追踪器，直击省钱痛点。'}
    ],
    'AI服务': [
        {'title': 'AI 玄学与心理抚慰', 'tags': ['算命', '塔罗', '解梦', '运势', '夸夸'], 'reason': '直接卖大模型能力（如对话、写作）打不过大厂。但把大模型包装成“算命先生”或“心理树洞”，受众广，变现直接。', 'strategy': '做重包装，做轻技术。Prompt 不需要多复杂，关键是UI要玄幻/治愈，流程要有仪式感（比如先抽卡、再等待几秒播放动画，最后出结果）。'},
        {'title': '傻瓜式的特定场景“填空机”', 'tags': ['小红书文案', '检讨书', '高情商回复', '朋友圈生成'], 'reason': '大众用户根本不想学 prompt。他们只需要解决当下的一个具体麻烦。', 'strategy': '藏起对话框。给用户几个下拉菜单或输入框（如：卖什么产品？有啥特点？什么语气？），一键生成特定格式的内容。把AI完全工具化。'}
    ],
    '咨询文娱': [
        {'title': '亚文化与小微圈层的内容聚合/工具', 'tags': ['短剧追踪', '小众偶像', '特定游戏圈', '播客'], 'reason': '大众文娱被巨头垄断，但细分亚文化圈层（如特定CP粉、某款独立游戏玩家）的工具极其匮乏。', 'strategy': '成为圈内人。用圈内黑话做UI，做该圈子急需的功能（如短剧更新时间表、偶像行程打卡、同人漫展地图），极易获得高忠诚度用户。'},
        {'title': '提供“伪陪伴”的极简数字宠物/挂件', 'tags': ['电子木鱼', '桌宠', '每日一句', '极简习惯'], 'reason': '用户需要毫无压力的精神寄托。', 'strategy': '不需要复杂的养成系统。可能只是每天登录点击一下听个响声，或者每天推送一句极具共鸣的丧/治愈语录。靠长期陪伴的静默感取胜。'}
    ]
}

def load_data():
    df = pd.read_csv(CSV_PATH, encoding='utf-8-sig')
    df['描述'] = df['描述'].fillna('')
    df['标签'] = df['标签'].fillna('')
    df['名称'] = df['名称'].astype(str).str.strip()
    return df

def categorize_product_type(row):
    """分类：头部大厂、疑似独立开发、普通"""
    text = str(row['名称']) + " " + str(row['描述'])
    
    # 头部特征优先匹配 (避免秘塔、元宝等被误伤)
    if any(nw in text for nw in NON_INDIE_WORDS):
        return '头部大厂'
        
    # 独立特征强匹配
    if any(w in text for w in INDIE_WORDS):
        return '独立开发'
        
    # 弱特征推测（描述中包含极简工具且没有企业包装词汇）
    weak_indie = ['极简', '轻量', '小工具', '无广告', '免费工具']
    if any(w in text for w in weak_indie):
        return '独立开发'
        
    return '普通玩家'

    # 删除了原有的基于单个叹号的情绪算法，改为后面直接基于特征词提取现象

def extract_custom_keywords(text_series, topK=20):
    text = " ".join(text_series.tolist())
    stop_words = set(['小程序', '平台', '提供', '服务', '专业', '用户', '解决', '帮助', '支持', '功能', '打造', '一个', '我们', '可以', '通过', '让你', '你的'])
    
    words = jieba.analyse.extract_tags(text, topK=topK*2, withWeight=True)
    filtered_words = [(w, weight) for w, weight in words if w not in stop_words and len(w) > 1]
    return filtered_words[:topK]

def build_executive_summary_html(df):
    """构建总部的全局洞察与图表"""
    stats = []
    total_apps = len(df)
    for cat, group in df.groupby('大类'):
        total = len(group)
        indie_ratio = (group['product_type'] == '独立开发').mean()
        head_ratio = (group['product_type'] == '头部大厂').mean()
        stats.append({
            '大类': cat,
            '总数量': total,
            '占比': total / total_apps,
            '独立占比': indie_ratio,
            '巨头占比': head_ratio
        })
    stats_df = pd.DataFrame(stats).sort_values('总数量', ascending=False)
    
    # 门类数量与比例统计饼图
    pie_data = [list(z) for z in zip(stats_df['大类'], stats_df['总数量'])]
    pie = (
        Pie(init_opts=opts.InitOpts(width="100%", height="350px"))
        .add("", pie_data, radius=["40%", "70%"])
        .set_global_opts(
            title_opts=opts.TitleOpts(title="各门类体量分布", pos_left="center"),
            legend_opts=opts.LegendOpts(orient="vertical", pos_top="15%", pos_left="2%")
        )
        .set_series_opts(label_opts=opts.LabelOpts(formatter="{b}: {c} ({d}%)"))
    )

    # 散点图修复 (确保数据点和标签能正确显示)
    y_data = [
        opts.ScatterItem(name=row['大类'], value=round(row['独立占比'], 3)) 
        for _, row in stats_df.iterrows()
    ]
    
    scatter = (
        Scatter(init_opts=opts.InitOpts(width="100%", height="400px"))
        .add_xaxis(stats_df['总数量'].tolist())
        .add_yaxis(
            "各门类定位", 
            y_data,
            label_opts=opts.LabelOpts(formatter="{b}", position="right", is_show=True, color="#333", font_weight="bold", font_size=12)
        )
        .set_global_opts(
            title_opts=opts.TitleOpts(title="全局红海/蓝海与小微友好度分布"),
            xaxis_opts=opts.AxisOpts(name="产品总数 (越靠右越红海)", type_="value", splitline_opts=opts.SplitLineOpts(is_show=True)),
            yaxis_opts=opts.AxisOpts(name="独立开发占比 (越靠上越友好)", type_="value", splitline_opts=opts.SplitLineOpts(is_show=True))
        )
    )

    # 统计表格
    display_df = stats_df.copy()
    display_df['占比'] = (display_df['占比'] * 100).map("{:.1f}%".format)
    display_df['独立占比'] = (display_df['独立占比'] * 100).map("{:.1f}%".format)
    display_df['巨头占比'] = (display_df['巨头占比'] * 100).map("{:.1f}%".format)
    table_html = display_df[['大类', '总数量', '占比', '独立占比', '巨头占比']].to_html(index=False, classes='table table-hover table-bordered text-center align-middle summary-table')
    
    html = f"""
    <div class="category-section" id="global-overview">
        <h2 class="cat-title">01. 执行摘要 / Executive Summary</h2>
        
        <div class="row mb-5 align-items-center">
            <div class="col-md-5">
                <div class="insight-box h-100">
                    <h4 class="insight-title">全局商业定调</h4>
                    <p style="color: var(--text-secondary); font-size: 15px; margin-bottom: 24px;">基于对 <strong>{total_apps}</strong> 款小程序的深度拆解与量化分析，核心宏观结论如下：</p>
                    <ul class="mb-0" style="padding-left: 20px; color: var(--text-main);">
                        <li class="mb-3"><strong>绝对红海区 (需避让)</strong>：气泡集中在右下角 (总数大且独立开发者占比极低)，表明大厂与企业矩阵已建立流量壁垒，入场成本过高。</li>
                        <li class="mb-3"><strong>长尾机会区 (小微友好)</strong>：气泡分布在左上角/中上部，表明尽管存在竞争，但独立开发者/小团队异常活跃，长尾痛点仍具挖掘价值。</li>
                        <li><strong>核心破局点</strong>：在巨头垄断格局下，避免"大而全"的平台级应用，寻找"跨界边缘标签"与"极致单点体验"。</li>
                    </ul>
                </div>
            </div>
            <div class="col-md-7">
                <div class="chart-box bg-white p-3 border rounded h-100">{scatter.render_embed()}</div>
            </div>
        </div>
        
        <div class="row align-items-center border rounded p-4 bg-white mt-4">
            <h4 class="mb-4 insight-title">门类大盘数据概览</h4>
            <div class="col-md-5">
                <div class="chart-box">{pie.render_embed()}</div>
            </div>
            <div class="col-md-7">
                <div class="table-responsive" style="border: none;">
                    {table_html}
                </div>
            </div>
        </div>
    </div>
    """
    return html

def build_category_analysis(cat, group_df):
    """为每个门类生成深度分析报告模块"""
    total_count = len(group_df)
    
    head_df = group_df[group_df['product_type'] == '头部大厂']
    indie_df = group_df[group_df['product_type'] == '独立开发']
    
    head_words = extract_custom_keywords(head_df['描述'], 15) if len(head_df) > 0 else []
    indie_words = extract_custom_keywords(indie_df['描述'], 15) if len(indie_df) > 0 else []
    
    # 词云：限定高度并居中
    wc_indie = (WordCloud(init_opts=opts.InitOpts(width="100%", height="280px"))
                .add("", indie_words, word_size_range=[15, 60])
                .set_global_opts(title_opts=opts.TitleOpts(title="小微/独立玩家 切入词云", pos_left="center")))
    
    wc_head = (WordCloud(init_opts=opts.InitOpts(width="100%", height="280px"))
               .add("", head_words, word_size_range=[15, 60])
               .set_global_opts(title_opts=opts.TitleOpts(title="巨头/大厂 垄断词云", pos_left="center")))
    
    # 标签条形图
    tags = group_df[group_df['标签'] != '']['标签'].tolist()
    tag_counts = Counter(tags).most_common(10)
    tag_names = [t[0] for t in tag_counts][::-1]
    tag_vals = [t[1] for t in tag_counts][::-1]
    
    bar_tags = (
        Bar(init_opts=opts.InitOpts(width="100%", height="560px"))
        .add_xaxis(tag_names)
        .add_yaxis("产品数", tag_vals)
        .reversal_axis()
        .set_series_opts(label_opts=opts.LabelOpts(position="right"))
        .set_global_opts(title_opts=opts.TitleOpts(title="Top 10 标签分布", pos_left="center"))
    )
    
    # 避让与对标表 (截断过长文本，防止破坏布局)
    avoid_list = head_df.sample(min(5, len(head_df)))[['名称', '描述']] if len(head_df) > 0 else pd.DataFrame(columns=['名称','描述'])
    avoid_list['避让原因'] = '带有官方/平台/大厂/聚合等宏大叙事特征'
    
    target_list = indie_df.sample(min(5, len(indie_df)))[['名称', '描述']] if len(indie_df) > 0 else pd.DataFrame(columns=['名称','描述'])
    target_list['对标价值'] = '切口小/痛点准/无大厂包袱'
    
    # 提取现象与洞察
    phenomenon_html = extract_phenomena_html(group_df, cat)
    if not phenomenon_html:
        phenomenon_html = "<p class='p-3 text-muted'>该门类暂无典型的现象级洞察库匹配。</p>"
        
    # 提取独立开发切入指南
    indie_rec_html = extract_indie_recommendations_html(cat)
    if not indie_rec_html:
        indie_rec_html = "<p class='p-3 text-muted'>暂无该门类的特定独立开发切入点建议。</p>"
    
    rare_tags = [t[0] for t in Counter(tags).most_common()[-10:] if t[1] > 0]
    rare_str = "、".join(rare_tags) if rare_tags else "暂无"
    
    head_keywords_str = "、".join([w[0] for w in head_words[:3]]) if head_words else "无"
    indie_keywords_str = "、".join([w[0] for w in indie_words[:3]]) if indie_words else "无"

    insight_html = f"""
    <div class="insight-box mt-4 mb-5">
        <h4 class="insight-title">【{cat}】行业现状与破局指南</h4>
        <ul class="mb-0" style="padding-left: 20px;">
            <li class="mb-2"><strong>大盘基数</strong>：本门类共计 <strong>{total_count}</strong> 款产品样本。</li>
            <li class="mb-2"><strong>巨头生态</strong>：大厂主要聚焦在 <span class="badge">{"</span> <span class='badge'>".join([w[0] for w in head_words[:3]]) if head_words else "无"}</span> 等宏大叙事与基础服务，构建流量壁垒。</li>
            <li class="mb-2"><strong>独立切入点</strong>：存活的独立开发者多主打 <span class="badge" style="background-color:#e6f4ea; color:#008060; border-color:#008060;">{"</span> <span class='badge' style='background-color:#e6f4ea; color:#008060; border-color:#008060;'>".join([w[0] for w in indie_words[:3]]) if indie_words else "无"}</span> 等具体高频痛点。</li>
            <li class="mb-2"><span style="color: var(--accent-red); font-weight: 600;">防坑红线</span>：避免搭建宽泛的平台型应用，不要在首屏心智上与大厂正面交锋。</li>
            <li><span style="color: var(--accent-blue); font-weight: 600;">边缘机会</span>：门类内存在 <span class="badge" style="background-color:#e6f0ff; color:#0066cc; border-color:#0066cc;">{"</span> <span class='badge' style='background-color:#e6f0ff; color:#0066cc; border-color:#0066cc;'>".join(rare_tags) if rare_tags else "暂无"}</span> 的跨界产品，此类细分长尾赛道巨头覆盖意愿低，具有挖掘价值。</li>
        </ul>
    </div>
    """

    html = f"""
    <div class="category-section" id="cat-{cat}">
        <h2 class="cat-title">【{cat}】深度洞察</h2>
        {insight_html}
        
        <div class="row mt-4 mb-4">
            <div class="col-md-7">
                <div class="card h-100">
                    <div class="card-header">词云分布：巨头策略 vs 独立玩家</div>
                    <div class="card-body bg-light p-3">
                        <div class="bg-white border rounded mb-3 p-2">{wc_indie.render_embed()}</div>
                        <div class="bg-white border rounded p-2">{wc_head.render_embed()}</div>
                    </div>
                </div>
            </div>
            <div class="col-md-5">
                <div class="card h-100">
                    <div class="card-header">Top 标签分布：主流与蓝海挖掘</div>
                    <div class="card-body bg-light p-3">
                        <div class="bg-white border rounded h-100 p-2">{bar_tags.render_embed()}</div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="row mt-4 mb-4">
            <div class="col-md-6 mb-4 mb-md-0">
                <div class="card h-100" style="border-top: 3px solid var(--accent-red);">
                    <div class="card-header border-bottom-0 pb-0">巨头避让名录 (高流量壁垒)</div>
                    <div class="card-body pt-3">
                        <div class="table-responsive border-0">
                            {avoid_list.to_html(index=False, classes='table mb-0')}
                        </div>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card h-100" style="border-top: 3px solid var(--accent-blue);">
                    <div class="card-header border-bottom-0 pb-0">独立玩家高分案例 (对标借鉴)</div>
                    <div class="card-body pt-3">
                        <div class="table-responsive border-0">
                            {target_list.to_html(index=False, classes='table mb-0')}
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <h4 class="insight-title mt-5 pt-3">现象颗粒度与社媒洞察</h4>
        {phenomenon_html}
        
        <h4 class="insight-title mt-5 pt-3">独立开发赛道推荐策略</h4>
        {indie_rec_html}
    </div>
    """
    return html

def extract_phenomena_html(group_df, cat):
    if cat not in PHENOMENON_DICT:
        return ""
    
    html_blocks = []
    for phenom in PHENOMENON_DICT[cat]:
        # find matching mini programs
        keywords = phenom['keywords']
        def count_matches(text):
            return sum(1 for k in keywords if k in text)
        
        temp_df = group_df.copy()
        temp_df['phenom_match'] = temp_df['描述'].apply(count_matches) + temp_df['名称'].apply(count_matches)
        matches = temp_df[temp_df['phenom_match'] > 0].sort_values('phenom_match', ascending=False).head(3)
        
        apps_html = ""
        if len(matches) > 0:
            apps_html = "<ul class='mt-2 mb-0'>" + "".join([f"<li><strong>{r['名称']}</strong>：<span class='text-muted'>{r['描述']}</span></li>" for _, r in matches.iterrows()]) + "</ul>"
        else:
            apps_html = "<p class='text-muted small mt-2 mb-0'>暂无非常典型的代表案例</p>"
            
        block = f"""
        <div class="phenom-box">
            <h5 class="phenom-title">{phenom['name']}</h5>
            <p style="color: var(--text-secondary); margin-bottom: 20px;"><strong>现象洞察</strong>：{phenom['insight']}</p>
            <div style="background-color: var(--bg-body); padding: 16px; border-radius: 6px; border: 1px solid var(--border-color);">
                <div style="font-size: 12px; font-weight: 600; color: var(--text-secondary); margin-bottom: 8px; text-transform: uppercase;">代表案例</div>
                {apps_html}
            </div>
        </div>
        """
        html_blocks.append(block)
        
    return "".join(html_blocks)

def extract_indie_recommendations_html(cat):
    if cat not in INDIE_RECOMMENDATIONS:
        return ""
    
    html_blocks = []
    for rec in INDIE_RECOMMENDATIONS[cat]:
        tags_html = "".join([f"<span class='rec-tag'>{t}</span>" for t in rec['tags']])
        block = f"""
        <div class="rec-box">
            <h5 class="rec-title">{rec['title']}</h5>
            <div class="mb-3">{tags_html}</div>
            <div class="mb-3">
                <span class="label-why">逻辑支撑</span>
                <span style="color: var(--text-secondary); font-size: 15px;">{rec['reason']}</span>
            </div>
            <div>
                <span class="label-how">切入策略</span>
                <span style="color: var(--text-secondary); font-size: 15px;">{rec['strategy']}</span>
            </div>
        </div>
        """
        html_blocks.append(block)
        
    return "".join(html_blocks)

def build_social_media_scripts(df):
    """自动生成社媒爆款脚本模板"""
    anxiety_items = df[df['emo_tags'].str.contains('焦虑', na=False)].sort_values('emo_score', ascending=False).head(3)
    funny_items = df[df['emo_tags'].str.contains('搞笑', na=False)].sort_values('emo_score', ascending=False).head(3)
    
    anxiety_list = "".join([f"<li><strong>{row['名称']}</strong>：{row['描述']}</li>" for _, row in anxiety_items.iterrows()])
    funny_list = "".join([f"<li><strong>{row['名称']}</strong>：{row['描述']}</li>" for _, row in funny_items.iterrows()])
    
    html = f"""
    <div class="category-section mt-5 bg-light border border-3 border-dark" id="social-scripts">
        <h2 class="cat-title text-dark pb-2 border-bottom border-dark">🎬 附加掉落：一键生成社媒爆款脚本</h2>
        <p class="lead">基于本次 6000+ 小程序的挖掘，我为你准备了两个可直接用来录口播或发小红书的脚本骨架：</p>
        
        <div class="row">
            <div class="col-md-6 mb-4 mb-md-0">
                <div class="card border-warning h-100 shadow-sm">
                    <div class="card-header bg-warning text-dark fw-bold">脚本 1：打工人共鸣向 (爆款潜力：⭐⭐⭐⭐⭐)</div>
                    <div class="card-body">
                        <p><strong>[标题]</strong> 扒了6000个微信小程序，我发现打工人为了苟活到底有多拼！</p>
                        <p><strong>[黄金前3秒]</strong> 你敢信吗？现在最火的小程序早就不是游戏了，而是专门用来给打工人“续命”的奇葩神器！</p>
                        <p><strong>[高潮展示]</strong> 看看这几个让人看了想哭又想笑的工具：<br>
                        <ul>{anxiety_list if anxiety_list else "<li>（暂无极度焦虑样本）</li>"}</ul>
                        </p>
                        <p><strong>[价值升华]</strong> 这些工具背后，是我们每一个不想卷又不敢躺平的社畜。苦工具久矣的大家，其实只是想要一点点对生活的掌控感罢了。</p>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card border-info h-100 shadow-sm">
                    <div class="card-header bg-info text-white fw-bold">脚本 2：猎奇搞笑向 (爆款潜力：⭐⭐⭐⭐)</div>
                    <div class="card-body">
                        <p><strong>[标题]</strong> 离大谱！盘点微信里那些让你惊掉下巴的奇葩小程序</p>
                        <p><strong>[黄金前3秒]</strong> 永远不要低估独立开发者的脑洞！今天给你们盘点几个离谱到家的小程序，看完我直接怀疑人生。</p>
                        <p><strong>[高潮展示]</strong> 排名第一的居然是这个：<br>
                        <ul>{funny_list if funny_list else "<li>（暂无极度搞笑样本）</li>"}</ul>
                        </p>
                        <p><strong>[互动引导]</strong> 你们还用过什么奇葩小程序？评论区说出来让我长长见识！</p>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """
    return html

def generate_ultimate_report():
    df = load_data()
    
    # 数据预计算打标
    df['product_type'] = df.apply(categorize_product_type, axis=1)
    
    # 导航
    cats = df['大类'].unique().tolist()
    nav_links = "".join([f'<li class="nav-item"><a class="nav-link" href="#cat-{cat}">{cat}</a></li>' for cat in cats])
    
    exec_summary = build_executive_summary_html(df)
    
    cat_htmls = ""
    for cat in cats:
        group_df = df[df['大类'] == cat]
        cat_htmls += build_category_analysis(cat, group_df)

    final_html = f"""
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="utf-8">
        <title>竞品选品与社媒洞察终极报告</title>
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
        <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.1/dist/echarts.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/echarts-wordcloud@2.1.0/dist/echarts-wordcloud.min.js"></script>
        <style>
            :root {{
                --primary-color: #000000;
                --text-main: #1a1a1a;
                --text-secondary: #666666;
                --bg-body: #fafafa;
                --bg-card: #ffffff;
                --border-color: #eaeaea;
                --accent-blue: #0066cc;
                --accent-green: #008060;
                --accent-red: #e00000;
            }}

            body {{ 
                background-color: var(--bg-body); 
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
                color: var(--text-main);
                overflow-x: hidden;
                line-height: 1.6;
            }}
            
            /* Sidebar */
            .sidebar {{ 
                position: fixed; top: 0; bottom: 0; left: 0; 
                padding: 40px 24px; 
                background-color: var(--bg-card); 
                width: 280px; 
                border-right: 1px solid var(--border-color);
                overflow-y: auto; z-index: 1000; 
            }}
            .sidebar h5 {{ 
                font-size: 13px; font-weight: 600; text-transform: uppercase; 
                color: var(--text-secondary); letter-spacing: 1px; margin-bottom: 24px; 
            }}
            .sidebar .nav-link {{ 
                font-weight: 500; color: var(--text-main); padding: 10px 16px; 
                border-radius: 6px; margin-bottom: 4px; font-size: 14px; 
                transition: all 0.2s ease;
            }}
            .sidebar .nav-link:hover {{ background-color: #f5f5f5; }}
            .sidebar .nav-link.text-danger {{ color: var(--primary-color) !important; font-weight: 600; }}
            
            /* Main Content */
            .main-content {{ margin-left: 280px; padding: 60px 80px; max-width: 1600px; }}
            
            .category-section {{ 
                background: var(--bg-card); padding: 48px; border-radius: 12px; 
                margin-bottom: 64px; border: 1px solid var(--border-color);
                box-shadow: 0 4px 24px rgba(0,0,0,0.02);
            }}
            
            /* Typography */
            h1.main-title {{ font-size: 42px; font-weight: 700; color: var(--text-main); letter-spacing: -1px; margin-bottom: 16px; }}
            .subtitle {{ color: var(--text-secondary); font-size: 18px; font-weight: 400; }}
            .cat-title {{ font-weight: 700; color: var(--text-main); font-size: 28px; margin-bottom: 32px; padding-bottom: 16px; border-bottom: 1px solid var(--border-color); letter-spacing: -0.5px; }}
            
            /* Boxes & Cards */
            .insight-box {{ background: var(--bg-body); border-radius: 8px; padding: 32px; border: 1px solid var(--border-color); }}
            .insight-title {{ font-size: 18px; font-weight: 600; margin-bottom: 20px; color: var(--text-main); }}
            
            .card {{ border-radius: 8px; border: 1px solid var(--border-color); box-shadow: none; transition: none; overflow: hidden; }}
            .card-header {{ background-color: var(--bg-card); font-size: 15px; padding: 20px 24px; font-weight: 600; border-bottom: 1px solid var(--border-color); color: var(--text-main); }}
            .card-body {{ padding: 24px; }}
            
            .phenom-box, .rec-box {{ background-color: var(--bg-card); border-radius: 8px; border: 1px solid var(--border-color); padding: 24px; margin-bottom: 24px; }}
            .phenom-title, .rec-title {{ font-size: 16px; font-weight: 600; margin-bottom: 16px; color: var(--text-main); }}
            
            /* Tables */
            .table-responsive {{ border-radius: 8px; border: 1px solid var(--border-color); overflow: hidden; }}
            table {{ table-layout: fixed; width: 100%; word-wrap: break-word; word-break: break-all; margin-bottom: 0 !important; font-size: 14px; }}
            .table th {{ background-color: var(--bg-body); font-weight: 600; text-align: left; color: var(--text-secondary); padding: 16px 20px; border-bottom: 1px solid var(--border-color); border-top: none; }}
            .table td {{ vertical-align: middle; padding: 16px 20px; border-bottom: 1px solid var(--border-color); color: var(--text-main); }}
            .table tbody tr:last-child td {{ border-bottom: none; }}
            
            .card-body .table th:nth-child(1), .card-body .table td:nth-child(1) {{ width: 25%; font-weight: 600; color: var(--text-main); }}
            .card-body .table th:nth-child(2), .card-body .table td:nth-child(2) {{ width: 50%; color: var(--text-secondary); }}
            .card-body .table th:nth-child(3), .card-body .table td:nth-child(3) {{ width: 25%; }}
            
            /* Summary Table */
            .summary-table {{ table-layout: auto; border: none; }}
            .summary-table th, .summary-table td {{ text-align: left !important; white-space: nowrap; }}
            .summary-table th {{ background-color: var(--bg-card); color: var(--text-secondary); }}
            .summary-table th:nth-child(1), .summary-table td:nth-child(1) {{ font-weight: 600; color: var(--text-main); }}
            
            /* Badges / Labels */
            .badge {{ padding: 4px 8px; font-weight: 500; border-radius: 4px; font-size: 12px; background-color: #f0f0f0; color: #333; border: 1px solid #e0e0e0; }}
            .rec-tag {{ display: inline-block; padding: 6px 12px; font-weight: 500; border-radius: 4px; font-size: 13px; background-color: #374151; color: #ffffff; margin-right: 8px; margin-bottom: 4px; }}
            .label-why, .label-how {{ display: inline-block; font-size: 12px; font-weight: 600; padding: 4px 8px; border-radius: 4px; margin-right: 8px; }}
            .label-why {{ background-color: #f5f5f5; color: var(--text-main); border: 1px solid var(--border-color); }}
            .label-how {{ background-color: #f5f5f5; color: var(--text-main); border: 1px solid var(--border-color); }}
            
            /* Chart Box */
            .chart-box {{ width: 100%; overflow: hidden; }}
            
            /* Utility */
            .text-muted {{ color: var(--text-secondary) !important; }}
        </style>
    </head>
    <body>
        <nav class="sidebar">
            <h5>导航目录</h5>
            <ul class="nav flex-column">
                <li class="nav-item"><a class="nav-link text-danger" href="#global-overview">执行摘要</a></li>
                <li class="nav-item"><hr class="my-3" style="border-color: var(--border-color); opacity: 1;"></li>
                {nav_links}
            </ul>
        </nav>

        <main class="main-content">
            <div class="mb-5 pb-4 border-bottom" style="border-color: var(--border-color) !important;">
                <h1 class="main-title">微信小程序 6 大门类商业选品与内容洞察</h1>
                <p class="subtitle mt-2">独立开发避坑指南及社媒洞察深度报告</p>
            </div>
            
            {exec_summary}
            {cat_htmls}
            
            <footer class="text-left my-5 pb-4 pt-4 text-muted">
                <p class="mb-1" style="font-size: 14px;">Data Analysis & Report Engine © 2026</p>
            </footer>
        </main>
    </body>
    </html>
    """
    
    out_path = os.path.join(BASE_DIR, "竞品选品与社媒洞察终极报告.html")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(final_html)
    
    print(f"终极排版修复版报告已生成: {out_path}")

if __name__ == "__main__":
    generate_ultimate_report()
