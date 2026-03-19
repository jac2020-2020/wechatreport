# -*- coding: utf-8 -*-
"""
微信小程序竞品信息提取脚本（视觉模型版）
使用阿里云 Qwen3-VL-Flash 视觉理解模型，从截图中提取每个小程序的 名称、描述、标签
需配置 DASHSCOPE_API_KEY：在脚本同目录或上级目录放 .env 文件，内容为 DASHSCOPE_API_KEY=sk-xxx
"""

import base64
import json
import os
import re
import pandas as pd  # type: ignore

# 从 .env 加载 DASHSCOPE_API_KEY（可选，避免每次手动设置）
try:
    from dotenv import load_dotenv
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    load_dotenv(os.path.join(script_dir, '.env'))
    load_dotenv(os.path.join(parent_dir, '.env'))
except ImportError:
    pass

# 图片所在目录（与脚本同目录）
IMG_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_EXCEL = os.path.join(IMG_DIR, '兴趣交友_小程序列表.xlsx')
OUTPUT_CSV = os.path.join(IMG_DIR, '兴趣交友_小程序列表.csv')

# 视觉模型配置（qwen3-vl-flash 速度更快、成本更低）
MODEL_NAME = 'qwen3-vl-flash'
BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'

EXTRACT_PROMPT = '''这是一张微信小程序「兴趣交友」类目的截图。请识别图中每个小程序条目（左侧有图标，右侧有文字），提取每个小程序的：
1. name：小程序名称（第一行）
2. description：小程序描述/简介（第二行，若有）
3. tag：标签（第三行，如 笔记/社交/婚恋 等，若无则留空）

要求：
- 忽略顶部状态栏、导航栏（如「兴趣交友」「发现」）
- 只输出一个 JSON 数组，不要其他文字。格式示例：
[{"name":"xxx","description":"xxx","tag":"xxx"},{"name":"yyy","description":"yyy","tag":""}]
'''


def encode_image_to_base64(img_path):
    """将本地图片转为 Base64 Data URL"""
    ext = os.path.splitext(img_path)[1].lower()
    mime_map = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}
    mime = mime_map.get(ext, 'image/png')
    with open(img_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    return f'data:{mime};base64,{b64}'


def call_vision_api(img_path, api_key):
    """调用 Qwen 视觉模型提取小程序信息"""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError('请先安装: pip install openai')

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    image_url = encode_image_to_base64(img_path)

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                'role': 'user',
                'content': [
                    {'type': 'image_url', 'image_url': {'url': image_url}},
                    {'type': 'text', 'text': EXTRACT_PROMPT},
                ],
            },
        ],
    )

    content = completion.choices[0].message.content
    if not content or not content.strip():
        return []

    return parse_model_response(content)


def parse_model_response(content):
    """从模型返回文本中解析 JSON 数组"""
    content = content.strip()
    # 尝试提取 JSON 数组（可能被 markdown 包裹）
    match = re.search(r'\[[\s\S]*\]', content)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, list):
                entries = []
                for item in data:
                    if isinstance(item, dict):
                        name = item.get('name', item.get('名称', ''))
                        desc = item.get('description', item.get('描述', item.get('desc', '')))
                        tag = item.get('tag', item.get('标签', ''))
                        if name:
                            entries.append({
                                'name': str(name).strip(),
                                'description': str(desc).strip() if desc else '',
                                'tag': str(tag).strip() if tag else '',
                            })
                return entries
        except json.JSONDecodeError:
            pass
    return []


def process_images():
    """批量处理图片，提取信息并去重"""
    api_key = os.getenv('DASHSCOPE_API_KEY')
    if not api_key:
        print('错误：请先设置环境变量 DASHSCOPE_API_KEY')
        print('获取 API Key: https://help.aliyun.com/zh/model-studio/get-api-key')
        return []

    all_entries = []
    seen_names = set()
    img_exts = ('.png', '.jpg', '.jpeg')
    files = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith(img_exts)])

    print(f'共 {len(files)} 张图片待处理（使用 {MODEL_NAME}）...')

    for i, filename in enumerate(files, 1):
        img_path = os.path.join(IMG_DIR, filename)
        if not os.path.isfile(img_path):
            continue
        try:
            entries = call_vision_api(img_path, api_key)
            for e in entries:
                key = e['name'].strip()
                if key and key not in seen_names:
                    seen_names.add(key)
                    e['来源图片'] = filename
                    all_entries.append(e)
            print(f'  [{i}/{len(files)}] {filename} -> {len(entries)} 条')
        except Exception as ex:
            print(f'  [{i}/{len(files)}] {filename} 出错: {ex}')

    return all_entries


def main():
    print('=' * 50)
    print('微信小程序信息提取（Qwen 视觉模型）')
    print('=' * 50)

    entries = process_images()

    if not entries:
        print('未提取到任何有效条目。')
        return

    df = pd.DataFrame(entries)
    df = df[['name', 'description', 'tag', '来源图片']]
    df.columns = ['名称', '描述', '标签', '来源图片']

    excel_path = OUTPUT_EXCEL
    try:
        df.to_excel(excel_path, index=False, engine='openpyxl')
    except PermissionError:
        from datetime import datetime
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        excel_path = os.path.join(IMG_DIR, f'兴趣交友_小程序列表_{stamp}.xlsx')
        df.to_excel(excel_path, index=False, engine='openpyxl')
        print('提示：原 Excel 文件可能被占用，已另存为:', excel_path)

    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

    print('')
    print(f'完成！共提取 {len(entries)} 条（去重后）')
    print(f'Excel: {excel_path}')
    print(f'CSV:   {OUTPUT_CSV}')


if __name__ == '__main__':
    main()
