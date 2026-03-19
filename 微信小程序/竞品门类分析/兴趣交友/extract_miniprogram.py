# -*- coding: utf-8 -*-
"""
微信小程序竞品信息提取脚本
从截图中提取每个小程序的 名称、描述、标签，输出到 Excel
"""

import os
import re
import numpy as np  # type: ignore
from paddleocr import PaddleOCR  # type: ignore
import pandas as pd  # type: ignore

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# 图片所在目录（与脚本同目录）
IMG_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_EXCEL = os.path.join(IMG_DIR, '兴趣交友_小程序列表.xlsx')
OUTPUT_CSV = os.path.join(IMG_DIR, '兴趣交友_小程序列表.csv')

# 需要过滤掉的界面文字（含状态栏、推广文案等）
SKIP_TEXTS = {'兴趣交友', '广告', '全部', '搜索', '发现', '我', '微信'}
# 状态栏时间格式，不应作为名称
TIME_PATTERN = re.compile(r'^\d{1,2}:\d{2}$')
DEBUG = False  # 调试模式：设为 True 可打印 OCR 行数、间距


def get_center_from_box(box):
    """从文本框坐标获取中心 (cx, cy)"""
    try:
        arr = np.array(box)
        if arr.ndim == 2:
            cx = float(arr[:, 0].mean())
            cy = float(arr[:, 1].mean())
        else:
            cx = sum(p[0] for p in box) / len(box)
            cy = sum(p[1] for p in box) / len(box)
        return cx, cy
    except Exception:
        return 0, 0


def get_img_size(img_path):
    """获取图片宽高"""
    if not HAS_CV2:
        return None, None
    try:
        img = cv2.imread(img_path)
        if img is not None:
            h, w = img.shape[:2]
            return w, h
    except Exception:
        pass
    return None, None


def parse_ocr_to_entries(ocr_result, img_path=None):
    """
    将 OCR 结果解析为小程序条目列表（兼容 PaddleOCR v2/v3）
    每个条目：名称、描述、标签
    空间过滤：排除顶部绿色区域、左侧图标区域
    """
    lines = []
    img_w, img_h = get_img_size(img_path) if img_path else (None, None)

    # PaddleOCR v3 格式：result 为 [OCRResult, ...]，每项有 rec_texts、rec_boxes
    if ocr_result and len(ocr_result) > 0:
        first = ocr_result[0]
        rec_texts = rec_boxes = None
        try:
            rec_texts = first['rec_texts']
            rec_boxes = first['rec_boxes']
        except (TypeError, KeyError, IndexError):
            pass
        if rec_texts is not None and rec_boxes is not None:
            try:
                boxes = rec_boxes.tolist() if hasattr(rec_boxes, 'tolist') else rec_boxes
            except Exception:
                boxes = list(rec_boxes) if rec_boxes is not None else []
            n = min(len(rec_texts), len(boxes))
            for i in range(n):
                raw = rec_texts[i]
                text = (raw[0] if isinstance(raw, (tuple, list)) else raw)
                if not isinstance(text, str):
                    continue
                text = str(text).strip()
                if not text or text in SKIP_TEXTS:
                    continue
                if re.match(r'^[\d\s\.]+$', text):
                    continue
                if TIME_PATTERN.match(text):
                    continue
                if len(text) <= 1 or text == 'n':
                    continue
                cx, cy = get_center_from_box(boxes[i])
                if img_w and img_h:
                    if cy < img_h * 0.18:
                        continue
                    if cx < img_w * 0.25:
                        continue
                lines.append((cy, text))

    # PaddleOCR v2 旧格式：[[[box], (text, conf)], ...]
    if not lines and ocr_result and ocr_result[0]:
        raw_lines = ocr_result[0] if isinstance(ocr_result[0], (list, tuple)) else []
        for line in raw_lines:
            if not isinstance(line, (list, tuple)) or len(line) < 2:
                continue
            raw = line[1]
            text = (raw[0] if isinstance(raw, (tuple, list)) else raw)
            if not isinstance(text, str):
                continue
            text = str(text).strip()
            if not text or text in SKIP_TEXTS:
                continue
            if re.match(r'^[\d\s\.]+$', text):
                continue
            if TIME_PATTERN.match(text):
                continue
            if len(text) <= 1 or text == 'n':
                continue
            try:
                cx, cy = get_center_from_box(line[0])
            except Exception:
                cx, cy = 0, 0
            if img_w and img_h:
                if cy < img_h * 0.18:
                    continue
                if cx < img_w * 0.25:
                    continue
            lines.append((cy, text))

    if not lines:
        return []

    lines.sort(key=lambda x: x[0])

    # 自适应阈值：根据相邻行间距分布，取较大间隙作为“新条目”分界
    gaps = []
    for i in range(1, len(lines)):
        gaps.append(lines[i][0] - lines[i - 1][0])
    if gaps:
        sg = sorted(gaps)
        gap_threshold = max(8, sg[len(gaps) // 2])
    else:
        gap_threshold = 15

    if DEBUG and lines:
        print(f'    [DEBUG] OCR行数:{len(lines)} 阈值:{gap_threshold:.0f} 间距:{min(gaps):.0f}-{max(gaps):.0f}')

    entries = []
    current = []
    prev_y = None

    for y, text in lines:
        if prev_y is not None and (y - prev_y) > gap_threshold and current:
            entry = _infer_entry(current)
            if entry and entry.get('name'):
                entries.append(entry)
            current = []
        current.append((y, text))
        prev_y = y

    if current:
        entry = _infer_entry(current)
        if entry and entry.get('name'):
            entries.append(entry)

    # 若行数多但只得到 1 条，尝试：(1)更小阈值 (2)固定每3行=1条
    if len(lines) >= 9 and len(entries) <= 1:

        def _split_by_gap(t):
            out, cur, py = [], [], None
            for y, text in lines:
                if py is not None and (y - py) > t and cur:
                    e = _infer_entry(cur)
                    if e and e.get('name'):
                        out.append(e)
                    cur = []
                cur.append((y, text))
                py = y
            if cur:
                e = _infer_entry(cur)
                if e and e.get('name'):
                    out.append(e)
            return out

        for try_thresh in [12, 10, 8, 6]:
            entries = _split_by_gap(try_thresh)
            if len(entries) > 1:
                if DEBUG:
                    print(f'    [DEBUG] 使用阈值 {try_thresh} 得到 {len(entries)} 条')
                break

        # 仍只有1条时，用智能分组：支持 4行(名称被拆)/3行/2行
        if len(entries) <= 1 and len(lines) >= 4:
            entries = []
            i = 0
            while i < len(lines):
                consumed = False
                if i + 4 <= len(lines):
                    t0, t1, t2, t3 = lines[i][1], lines[i+1][1], lines[i+2][1], lines[i+3][1]
                    if (_is_valid_tag(t3) and len(t0) <= 6 and len(t1) <= 6 and
                            len(t2) > 10 and not re.search(r'[A-Za-z]', t0 + t1)):
                        merged = [(lines[i][0], t0 + t1), lines[i+2], lines[i+3]]
                        e = _infer_entry(merged)
                        if e and e.get('name'):
                            entries.append(e)
                            i += 4
                            consumed = True
                if not consumed and i + 3 <= len(lines):
                    chunk = lines[i:i + 3]
                    third = chunk[2][1]
                    if _is_valid_tag(third):
                        e = _infer_entry(chunk)
                        if e and e.get('name'):
                            entries.append(e)
                            i += 3
                            consumed = True
                    else:
                        e = _infer_entry(lines[i:i + 2])
                        if e and e.get('name'):
                            entries.append(e)
                            i += 2
                            consumed = True
                if not consumed and i + 2 <= len(lines):
                    e = _infer_entry(lines[i:i + 2])
                    if e and e.get('name'):
                        entries.append(e)
                    i += 2
                elif not consumed and i < len(lines):
                    e = _infer_entry(lines[i:i + 1])
                    if e and e.get('name'):
                        entries.append(e)
                    i += 1
            if DEBUG and entries:
                print(f'    [DEBUG] 改用智能分组，得到 {len(entries)} 条')

    return entries


def _is_valid_tag(s):
    """标签必须是已知类别词（婚恋/笔记等），禁止萌宠/顺伴/OneDAO等"""
    KNOWN_TAGS = {
        '笔记', '社交', '商业服务', '婚恋', '问答', '教育', '生活','商家自营','笔记',
        '工具', '游戏', '金融', '购物', '出行', '美食', '娱乐',
        '健康', '旅游', '运动', '母婴', '房产', '汽车', '其他',
    }
    return s in KNOWN_TAGS


def _infer_entry(lines):
    """
    从一组行推断 名称、描述、标签
    结构（自上而下）：红框=名称 | 蓝框=描述 | 绿框=标签
    """
    texts = [t for _, t in lines]
    if not texts:
        return None

    if TIME_PATTERN.match(texts[0]):
        return None
    if len(texts) == 1 and len(texts[0]) > 80:
        return None

    name = ''
    desc = ''
    tag = ''

    if len(texts) == 1:
        name = texts[0]
    elif len(texts) == 2:
        if _is_valid_tag(texts[1]):
            name = texts[0]
            tag = texts[1]
        else:
            name = texts[0]
            desc = texts[1]
    else:
        name = texts[0]
        if _is_valid_tag(texts[-1]):
            tag = texts[-1]
            desc = ' '.join(texts[1:-1])
        else:
            desc = ' '.join(texts[1:])

    if not name or len(name) > 50 or TIME_PATTERN.match(name):
        return None

    return {'name': name, 'description': desc, 'tag': tag}


def process_images():
    """批量处理图片，提取信息并去重"""
    # enable_mkldnn=False 用于规避 Windows 下 oneDNN 兼容性错误
    ocr = PaddleOCR(
        use_textline_orientation=True,
        lang='ch',
        device='cpu',
        enable_mkldnn=False,
    )

    all_entries = []
    seen_names = set()
    img_exts = ('.png', '.jpg', '.jpeg')
    files = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith(img_exts)])
    files = files[:1]  # 仅处理前 1 张，测试用。正式跑全量时取消此行注释。

    print(f'共 {len(files)} 张图片待处理...')

    for i, filename in enumerate(files, 1):
        img_path = os.path.join(IMG_DIR, filename)
        try:
            result = ocr.predict(img_path)
            entries = parse_ocr_to_entries(result, img_path)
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
    print('='*50)
    print('微信小程序信息提取 (PaddleOCR)')
    print('='*50)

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
