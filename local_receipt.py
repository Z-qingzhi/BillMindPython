"""BillMind 的本地单据提取规则，OCR 引擎本身不依赖业务逻辑。"""

import hashlib
import os
import re
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from threading import local

import numpy as np
from PIL import Image

from billmind import (
    CUSTOMER, DATE_LABEL, DIGITS, NUMERIC, UPPER_AMOUNT, UPPER_MISREADS, Stopped,
    extract_receipt, normalized_amount, normalized_date, uppercase_amount,
)
from local_ocr import LocalOCR, LocalOCRError
from local_ocr.engine import red_ink_mask


TOTAL_LABEL = re.compile(r'价税合计|合计金额|金额合计|总金额|应收金额|应付金额|实收金额|总计|^合计')
MISREAD_TOTAL_LABEL = re.compile(r'[金冶]?计金额(?=\s*\(?大写)')
LABEL_SUFFIX = re.compile(r'^[\s(]*(?:(?:大写|小写)[\s)]*)?[:\s]*')
SIGNED_AMOUNT = rf'(?:-\s*)?{NUMERIC}'
CURRENCY = re.compile(rf'¥\s*({SIGNED_AMOUNT})(?![\d.,])')
PLAIN_AMOUNT = re.compile(rf'({SIGNED_AMOUNT})\s*元?\s*')
NEGATIVE_TAIL = re.compile(rf'\s*(-\s*{NUMERIC})(?![\d.,])')
MERGED_TOTAL = re.compile(rf'^(?P<upper>[^\d¥]{{1,32}}[元圆圓][整正])\s*(?P<small>{SIGNED_AMOUNT})\s*[!。]?$')
STAMPED_SMALL_HINT = re.compile(rf'({SIGNED_AMOUNT})\s*天?')
PHONE_FIELD = re.compile(r'^电话\s*[:：]\s*[0-9][0-9\s-]{5,}')
TOTAL_FOOTNOTE = re.compile(r'如对我行所售商品|使用前应根据产品')
NONZERO = f'[{DIGITS[1:]}]'
SECTION = rf'(?={NONZERO}|零|拾)(?:{NONZERO}仟)?(?:零?{NONZERO}佰)?(?:零?{NONZERO}拾)?(?:零?{NONZERO})?'
UPPER_INTEGER = re.compile(rf'零|拾{NONZERO}?|(?:(?:{SECTION}亿)?(?:零?{SECTION}万)?(?:零?{SECTION})?)')
CUSTOMER_COMPANY = re.compile(
    r'^\s*(?:[0-9【\[（(]{0,2}\s*)?(?:[客窖]?户(?:名称)?)[\s:，,]*([\u3400-\u9fffA-Za-z0-9·()]{2,48}?(?:有限公司|公司))'
    r'(?=\s*(?:[\u3400-\u9fff]{1,3}(?:先生|女士|生)|联系人|电话|联系电话|$))'
)
# 标题、左右页眉字段、左右合计字段。坐标为图像宽高的比例。
RECEIPT_PRIORITY_REGIONS = (
    (.20, 0, .78, .14), (.025, .145, .54, .28), (.52, .145, .96, .28),
    (.025, .58, .46, .78), (.52, .58, .93, .78),
)


def normalized_signed(value):
    compact = re.sub(r'\s+', '', value)
    amount = normalized_amount(compact.lstrip('-'))
    return '-' + amount if compact.startswith('-') and amount != '0' else amount


def complete_uppercase(text):
    negative = text.startswith('负')
    magnitude = text.removeprefix('负').translate(UPPER_MISREADS)
    match = UPPER_AMOUNT.fullmatch(magnitude)
    if not match or not UPPER_INTEGER.fullmatch(match[1]):
        return None
    amount = uppercase_amount(magnitude)
    return '-' + amount if negative and amount != '0' else amount


def fill_uppercase(text, small):
    # 只有缺字紧挨明确的金额单位、且整体位数可以对齐时，才从小写补位。
    match = re.fullmatch(r'(负?)([\u4e00-\u9fff□]+)([元圆圓])([\u4e00-\u9fff□]*)', text)
    if not match or bool(match[1]) != small.startswith('-'):
        return None
    text = re.sub(r'(?<=[仟佰])(?=[佰拾])', '□', text)
    known = DIGITS + '拾佰仟万亿元圆圓角分整正负'
    holes = [i for i, char in enumerate(text) if char not in known]
    if not holes or any(i + 1 == len(text) or text[i + 1] not in '拾佰仟万亿元圆圓角分' for i in holes):
        return None
    probe = ''.join('壹' if i in holes else char for i, char in enumerate(text))
    probe_value = complete_uppercase(probe)
    if probe_value is None or len(probe_value.lstrip('-').split('.')[0]) != len(small.lstrip('-').split('.')[0]):
        return None
    filled = list(probe)
    used_units = set()
    for i in holes:
        alternate = complete_uppercase(probe[:i] + '贰' + probe[i + 1:])
        if alternate is None:
            return None
        unit = abs(Decimal(alternate) - Decimal(probe_value))
        if not unit or unit in used_units:
            return None
        used_units.add(unit)
        digit = int(abs(Decimal(small)) // unit) % 10
        if digit == 0:
            return None
        filled[i] = DIGITS[digit]
    return complete_uppercase(''.join(filled))


def bounds(item):
    xs, ys = zip(*item.box)
    return min(xs), min(ys), max(xs), max(ys)


def line_y_at(item, x):
    # 用文字框左右两侧的中心估算票面倾斜，避免用绝对高度判断斜拍的同一行。
    left_top, left_bottom, right_top, right_bottom = sorted(item.box)
    left_x = (left_top[0] + left_bottom[0]) / 2
    right_x = (right_top[0] + right_bottom[0]) / 2
    left_y = (left_top[1] + left_bottom[1]) / 2
    right_y = (right_top[1] + right_bottom[1]) / 2
    slope = (right_y - left_y) / max(1, right_x - left_x)
    return left_y + slope * (x - left_x)


def total_amount(result, *, focused=False, details=None, total_crop=False):
    items = [(item, unicodedata.normalize('NFKC', item.text).replace('−', '-').strip())
             for item in result.items]
    labels = [(item, match) for item, line in items if (match := TOTAL_LABEL.search(line))]
    if not labels and any('金荣利销售单' in line for _, line in items):
        labels = [(item, match) for item, line in items if (match := MISREAD_TOTAL_LABEL.search(line))]
    currency, numeric, upper = {}, {}, {}
    unreadable_upper = set()

    def collect(item, line, *, uppercase_label=False):
        matches = list(CURRENCY.finditer(line))
        if matches:
            # 合计同行的 ￥金额可以和大写、备注落在同一个 OCR 文字块。
            currency.update((normalized_signed(match[1]), item) for match in matches)
            line = line[:matches[0].start()].strip()
        elif total_crop and uppercase_label and (merged := MERGED_TOTAL.fullmatch(line)):
            # 已定位的合计行重读时，允许大小写粘在一起且 ￥ 被漏读。
            numeric[normalized_signed(merged['small'])] = item
            line = merged['upper']
        elif tail := NEGATIVE_TAIL.search(line):
            upper_text = re.sub(r'\s+', '', line[:tail.start()]).replace('参', '叁')
            signed = normalized_signed(tail[1])
            if complete_uppercase(upper_text) == signed:
                # 裁剪重识别可能漏掉 ￥；只有完整大写与紧跟的负数一致才采用。
                numeric[signed] = item
                line = upper_text
        if not line:
            return
        if match := PLAIN_AMOUNT.fullmatch(line):
            numeric[normalized_signed(match[1])] = item
        else:
            # 大写金额必须从头到尾都合法，避免把「壹佰柴拾元整」截成「拾元整」。
            line = re.sub(r'\s+', '', line).replace('参', '叁')
            if (value := complete_uppercase(line)) is not None:
                upper[value] = item
            elif uppercase_label or (line[0] in DIGITS + '拾负' and re.search(r'[元圆圓]', line)):
                unreadable_upper.add(line)

    if not labels and focused:
        # 手工框选后，允许直接读取不带标题的合计金额。
        for item, line in items:
            collect(item, line)
    for label, match in labels:
        _, top, _, bottom = bounds(label)
        for item, line in items:
            if item is label:
                suffix = line[match.end():]
                prefix = LABEL_SUFFIX.match(suffix)
                collect(item, suffix[prefix.end():], uppercase_label='大写' in prefix[0])
                continue
            _, other_top, _, other_bottom = bounds(item)
            if abs(other_top + other_bottom - top - bottom) <= max(4, bottom - top):
                collect(item, line)
        # 手写合计常落在合计行下方，而表格的数量/金额小计占用本行；
        # 本行没有 ￥ 时，向下多看一格找带货币符号的手写合计。
        if not currency:
            window = max(4, (bottom - top) * 1.5)
            for item, line in items:
                if item is label or ('￥' not in line and '¥' not in line):
                    continue
                left, other_top, right, other_bottom = bounds(item)
                gap = (other_top + other_bottom - top - bottom) / 2
                if 0 < gap <= window:
                    collect(item, line)

    if not (currency or numeric or upper) and len(labels) == 1:
        label = labels[0][0]
        left, top, right, bottom = bounds(label)
        if right - left >= 3 * (bottom - top):
            for item, line in items:
                x0, y0, x1, y1 = bounds(item)
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                height = y1 - y0
                if (x0 >= right and CURRENCY.fullmatch(line)
                        and abs(y - line_y_at(label, x)) <= max(4, height / 2)):
                    collect(item, line)

    small = currency or numeric
    if details is not None:
        details.update(small=small, upper=upper, currency=currency, unreadable_upper=unreadable_upper)
    if len(upper) == 1:
        amount = next(iter(upper))
        if small.keys() - {amount}:
            return amount, labels, conflict_warning(amount, small)
        return amount, labels, ''
    if len(small) == 1:
        amount = next(iter(small))
        if upper:
            return amount, labels, '大写金额候选不唯一'
        if len(unreadable_upper) == 1:
            filled = fill_uppercase(next(iter(unreadable_upper)), amount)
            if filled is not None:
                warning = '大写缺字，已按小写补位'
                return filled, labels, f'{warning}，{conflict_warning(filled, small)}' if filled != amount else warning
        if unreadable_upper:
            return amount, labels, '大写金额无法确认'
        return amount, labels, ''
    return None, labels, ''


def total_without_label(result, image_size):
    """金荣利模板漏掉合计标题时，仅接受合计列附近的唯一 ￥ 金额。"""
    width, height = image_size
    titles = [item for item in result.items if '金荣利销售单' in item.text]
    if len(titles) != 1 or bounds(titles[0])[1] > height * .16:
        return None
    notes = [item for item in result.items if TOTAL_FOOTNOTE.search(item.text)]
    candidates = set()
    for item in result.items:
        left, top, right, bottom = bounds(item)
        x, y = (left + right) / 2, (top + bottom) / 2
        if not (.55 * width <= x <= .76 * width and .58 * height <= y <= .79 * height):
            continue
        line = unicodedata.normalize('NFKC', item.text).replace('−', '-').strip()
        match = CURRENCY.fullmatch(line)
        if match and any((note_bounds := bounds(note))[0] < left < note_bounds[2] + width * .10
                         and .5 * (bottom - top) <= line_y_at(note, x) - y <= 3.5 * (bottom - top)
                         for note in notes):
            candidates.add(normalized_signed(match[1]))
    return next(iter(candidates)) if len(candidates) == 1 else None


def conflict_warning(upper, small):
    values = ' / '.join(sorted(small))
    warning = f'大小写金额不一致（大写 {upper}，小写 {values}）'
    if len(small) != 1:
        return warning
    other = next(iter(small))
    left, _, left_fraction = upper.lstrip('-').partition('.')
    right, _, right_fraction = other.lstrip('-').partition('.')
    places = ('个', '十', '百', '千', '万', '十万', '百万', '千万', '亿')
    width = max(len(left), len(right))
    differences = ['负号'] if upper.startswith('-') != other.startswith('-') else []
    for i, (a, b) in enumerate(zip(reversed(left.zfill(width)), reversed(right.zfill(width)))):
        if a != b:
            differences.append((places[i] if i < len(places) else f'整数第{i + 1}') + '位')
    for label, a, b in zip(('角位', '分位'), left_fraction.ljust(2, '0'), right_fraction.ljust(2, '0')):
        if a != b:
            differences.append(label)
    return warning + '，差异：' + '、'.join(differences)


def record_pass(debug, result, crop, *, suppress_red=False, purpose=None):
    # 框选识别的坐标以裁剪区为原点，另记裁剪范围方便还原位置。
    debug['passes'].append({
        'crop': crop,
        'purpose': purpose,
        'suppress_red': suppress_red,
        'elapsed_seconds': result.elapsed,
        'items': [{'text': item.text, 'score': item.score,
                   'box': [[float(x), float(y)] for x, y in item.box]}
                  for item in result.items],
    })


def customer_company(result):
    # 兼容客户标签漏冒号或「客」误读成「窖」，只接受唯一的带公司后缀候选。
    candidates = {match[1] for line in result.texts
                  if (match := CUSTOMER_COMPANY.match(unicodedata.normalize('NFKC', line)))}
    return next(iter(candidates)) if len(candidates) == 1 else ''


def recover_customer(ocr, path, result, debug):
    if customer := customer_company(result):
        return customer
    # 已验证的金荣利模板中，客户栏位于页眉左侧，避开右侧日期和卖方名称。
    if not any('金荣利销售单' in text.replace(' ', '') for text in result.texts):
        return ''
    try:
        with Image.open(path) as image:
            width, height = image.size
        area = (int(width * .055), int(height * .165), int(width * .55), int(height * .255))
        retry = ocr.recognize(path, area)
    except (LocalOCRError, OSError) as error:
        if debug is not None:
            debug['customer_recheck_error'] = str(error)
        return ''
    if debug is not None:
        record_pass(debug, retry, area, purpose='customer')
    # 重读带里的短客户名（无公司后缀）也要能用，customer_company 只作兜底。
    return extract_receipt(retry.texts).customer or customer_company(retry)


def recover_customer_phone_overlap(ocr, path, result, customer, debug):
    # 客户框末尾多出「电」，且与同行带号码的电话框重叠时，按电话框边界重读客户。
    if len(customer) < 2 or not customer.endswith('电'):
        return customer
    fields = [(item, unicodedata.normalize('NFKC', item.text).strip()) for item in result.items]
    for item, line in fields:
        label = CUSTOMER.match(line)
        if not label or line[label.end():].strip() != customer:
            continue
        left, top, right, bottom = bounds(item)
        height = bottom - top
        for phone, text in fields:
            if not PHONE_FIELD.match(text):
                continue
            phone_left, phone_top, _, phone_bottom = bounds(phone)
            if not (0 < right - phone_left <= height and phone_left - left >= 2 * height
                    and min(bottom, phone_bottom) - max(top, phone_top) >= height / 2):
                continue
            padding = max(2, int(height * .08))
            area = (max(0, int(left)), max(0, int(top) - padding), int(phone_left), int(bottom) + padding)
            try:
                retry = ocr.decode_strip(path, area)
            except (LocalOCRError, OSError) as error:
                if debug is not None:
                    debug['customer_recheck_error'] = str(error)
                return customer
            if debug is not None:
                record_pass(debug, retry, area, purpose='customer_phone_boundary')
            expected = customer[:-1].rstrip()
            reread = extract_receipt(retry.texts).customer
            if reread == expected or (not reread and tuple(text.strip() for text in retry.texts) == (expected,)):
                return expected
            return customer
    return customer


def amount_crop(item, size, *, whole_row=False):
    width, height = size
    left, top, right, bottom = bounds(item)
    margin = max(2, (bottom - top) // 4)
    return (0 if whole_row else max(0, int(left - margin)),
            max(0, int(top - margin)),
            width if whole_row else min(width, int(right + margin + 1)),
            min(height, int(bottom + margin + 1)))


def recover_stamped_total(ocr, path, result, label, details, debug):
    # 原始小写没有识别出 ￥ 时，才尝试从被盖章的合计栏找第二份证据。
    if details['currency'] or not any('金荣利销售单' in text for text in result.texts):
        return None
    try:
        with Image.open(path) as image:
            width, height = image.size
            if not any('金荣利销售单' in item.text and bounds(item)[1] < .16 * height for item in result.items):
                return None
            candidates = []
            for item in result.items:
                left, top, right, bottom = bounds(item)
                x, y = (left + right) / 2, (top + bottom) / 2
                text = unicodedata.normalize('NFKC', item.text).replace('−', '-').strip()
                hint = STAMPED_SMALL_HINT.fullmatch(text)
                if hint and .55 * width <= x <= .74 * width and abs(line_y_at(label, x) - y) <= (bottom - top) / 2:
                    candidates.append((item, normalized_signed(hint[1])))
            if len(candidates) != 1:
                return None
            item, hint = candidates[0]
            left, top, right, bottom = bounds(item)
            margin = max(4, int((bottom - top) * .4))
            area = (max(0, int(left) - margin), max(0, int(top) - margin // 2),
                    min(width, int(right) + margin), min(height, int(bottom) + margin // 4))
            label_area = amount_crop(label, image.size)
            if not red_ink_mask(np.asarray(image.convert('RGB').crop(area))).any():
                return None
        retry = ocr.recognize_red_channel_line(path, area)
        if debug is not None:
            record_pass(debug, retry, area, suppress_red=True, purpose='stamped_total')
        money = {normalized_signed(match[1]) for text in retry.texts
                 if (match := CURRENCY.fullmatch(unicodedata.normalize('NFKC', text).strip()))}
        if len(money) == len(details['unreadable_upper']) == 1:
            filled = fill_uppercase(next(iter(details['unreadable_upper'])), next(iter(money)))
            if filled is not None:
                return filled, '红章遮挡，按大写与重读小写补位'
        if details['upper']:
            upper_retry = ocr.decode_strip(path, label_area)
            if debug is not None:
                record_pass(debug, upper_retry, label_area, purpose='stamped_total_upper')
            checked = {}
            total_amount(upper_retry, focused=True, details=checked)
            if len(checked['upper']) == 1:
                candidate = next(iter(checked['upper']))
                if candidate in money or candidate == hint:
                    return candidate, '红章遮挡，重读大写与小写一致'
    except (RuntimeError, OSError, ValueError) as error:
        if debug is not None:
            debug['stamp_recheck_error'] = str(error)
    return None


def reread_uppercase(ocr, path, area, debug):
    result = ocr.decode_strip(path, area)
    if debug is not None:
        record_pass(debug, result, area, purpose='uppercase_total')
    candidates = {}
    total_amount(result, focused=True, details=candidates)
    # 裁剪后 OCR 可能把标签和大写拆成两个框，分别校验裁剪内的完整大写。
    return set(candidates['upper']) | {
        value for text in result.texts
        if (value := complete_uppercase(re.sub(r'\s+', '', text).replace('参', '叁'))) is not None
    }


def recheck_conflict(ocr, path, image, details, debug, amount, warning):
    # 重读用于核对差异，不覆盖整图已读到的完整大写。
    original_upper, upper_item = next(iter(details['upper'].items()))
    original_small = next(iter(details['small']))
    upper_area = amount_crop(upper_item, image.size)
    small_area = amount_crop(next(iter(details['small'].values())), image.size)
    reads = {}

    def read(area, *, suppress_red=False):
        key = area, suppress_red
        if key not in reads:
            # 已定位的单行裁剪直接送识别模型，跳过检测，节省约一秒。
            result = ocr.decode_strip(path, area, suppress_red=True) if suppress_red else ocr.decode_strip(path, area)
            if debug is not None:
                record_pass(debug, result, area, suppress_red=suppress_red)
            candidates = {}
            total_amount(result, focused=True, details=candidates)
            reads[key] = candidates
        return reads[key]

    try:
        upper_retry = reread_uppercase(ocr, path, upper_area, debug)
        small_retry = read(small_area)['small']
        # 细条重读可能丢末尾数字（如 19882 读成 198）；是整图小写的前缀时视为无新证据。
        if len(small_retry) == 1:
            value = next(iter(small_retry))
            if len(value) < len(original_small) and original_small.lstrip('-').startswith(value.lstrip('-')):
                small_retry = {}
        if upper_retry == {original_small} and (not small_retry or small_retry.keys() == {original_small}):
            return original_small, ''
        if upper_retry == small_retry.keys() == {original_upper}:
            return amount, ''
        if upper_retry == {original_upper}:
            if red_ink_mask(np.asarray(image.convert('RGB').crop(small_area))).any():
                cleaned_small = read(small_area, suppress_red=True)['small']
                if cleaned_small.keys() == {original_upper}:
                    return amount, warning + '，淡化红章后重读一致'
    except (LocalOCRError, OSError, RuntimeError) as error:
        if debug is not None:
            debug['recheck_error'] = str(error)
    return amount, warning


def accept_prioritized(result):
    """固定模板必须读齐页眉，且大小写合计各自只有一个值并一致。"""
    lines = [unicodedata.normalize('NFKC', text).strip() for text in result.texts]
    if not (any('金荣利销售单' in line.replace(' ', '') for line in lines)
            and any((label := CUSTOMER.match(line)) and line[label.end():].strip() for line in lines)
            and any((label := DATE_LABEL.match(line)) and normalized_date(line[label.end():], labeled=True) for line in lines)):
        return False
    info = extract_receipt(lines)
    if not info.customer or not info.date:
        return False
    details = {}
    amount, labels, warning = total_amount(result, details=details)
    return (amount is not None and len(labels) == 1 and not warning
            and details['upper'].keys() == details['small'].keys() == {amount})


def display_width(text):
    # 半角数字/字母的像素宽度约为全角汉字的一半多，估算切口位置时要加权。
    return sum(1.0 if ord(char) > 127 else .55 for char in text)


def reread_compressed_customer(ocr, path, result, customer, debug):
    # 客户行长行送识别模型会被压到固定宽度，复杂字容易误读（恩→想、凤→风）。
    # 行宽高比超过 8 时，只裁「客户：」和「电话：」之间那一段直接解码，恢复完整横向分辨率。
    fields = [(item, unicodedata.normalize('NFKC', item.text).strip()) for item in result.items]
    for item, line in fields:
        label = CUSTOMER.match(line)
        if not label or extract_receipt([line]).customer != customer:
            continue
        left, top, right, bottom = bounds(item)
        height = bottom - top
        if (right - left) <= 8 * height:
            return customer
        value = line[label.end():]
        split = re.search(r'(?:联系人|联系电话|电话|地址)', value)
        # 切口按像素宽度比例（数字加权 0.55）定在电话标签前，留一个字的余量。
        head = display_width(line[:label.end()] + (value[:split.start()] if split else value)) + 1
        fraction = head / display_width(line)
        cut = min(right, int(left + (right - left) * min(.95, max(.3, fraction)) + height * .6))
        if cut <= left or cut >= right:
            return customer
        area = (int(left), int(top), int(cut), int(bottom))
        try:
            retry = ocr.decode_strip(path, area)
        except (LocalOCRError, OSError, RuntimeError) as error:
            if debug is not None:
                debug['customer_strip_error'] = str(error)
            return customer
        if debug is not None:
            record_pass(debug, retry, area, purpose='customer_name')
        name = extract_receipt(retry.texts).customer
        if split is not None and name.endswith('电'):
            # 切口带进半个「电话」标签时，去掉黏连的「电」。
            name = name[:-1]
        # 切口不精准会把名字尾部截掉；按去空格后的长度比较——相同（修正误字）
        # 或长一字（补回漏字）才采纳，截短的一律拒绝。整图读法无空格时，
        # 采纳的名字也去空格（条带里多出的空格是识别噪声）。
        if name != customer and len(name.replace(' ', '')) in (
                len(customer.replace(' ', '')), len(customer.replace(' ', '')) + 1):
            if ' ' not in customer:
                name = name.replace(' ', '')
            return name
        return customer
    return customer


def recognize_receipt(ocr, path, crop=None, *, debug=None, prioritize=False):
    fast = False
    if prioritize and crop is None:
        # 金荣利单据上方是日期和客户，下方是合计。模板或字段不确定则继续读全部。
        try:
            result, fast = ocr.recognize_prioritized(path, RECEIPT_PRIORITY_REGIONS, accept_prioritized)
        except Exception as error:
            if debug is not None:
                debug['layout_error'] = str(error) or type(error).__name__
            result = ocr.recognize(path)
    else:
        result = ocr.recognize(path, crop)
    if debug is not None:
        record_pass(debug, result, crop, purpose='layout_fast' if fast else None)
    details = {}
    amount, labels, warning = total_amount(result, focused=crop is not None, details=details)
    if crop is None and len(labels) == 1:
        recovered = recover_stamped_total(ocr, path, result, labels[0][0], details, debug)
        if recovered is not None:
            amount, warning = recovered
        elif (not details['upper'] and details['unreadable_upper']
              and len(details['small']) == len(details['currency']) == 1):
            small = next(iter(details['currency']))
            try:
                with Image.open(path) as image:
                    area = amount_crop(labels[0][0], image.size)
                checked = reread_uppercase(ocr, path, area, debug)
                if checked == {small}:
                    amount, warning = small, ''
                elif len(checked) == 1:
                    warning = conflict_warning(next(iter(checked)), {small})
            except (LocalOCRError, OSError, RuntimeError) as error:
                if debug is not None:
                    debug['uppercase_recheck_error'] = str(error)
    conflict = (len(details['upper']) == len(details['small']) == 1
                and details['upper'].keys() != details['small'].keys()
                and amount in details['upper'])
    if (amount is None or conflict) and len(labels) == 1 and crop is None:
        with Image.open(path) as image:
            if conflict:
                amount, warning = recheck_conflict(ocr, path, image, details, debug, amount, warning)
            else:
                area = amount_crop(labels[0][0], image.size, whole_row=True)
                if area[3] > area[1]:
                    retry = ocr.decode_strip(path, area)
                    if debug is not None:
                        record_pass(debug, retry, area)
                    amount, _, warning = total_amount(retry, total_crop=True)
    elif amount is None and not labels and crop is None and any('￥' in text or '¥' in text for text in result.texts):
        with Image.open(path) as image:
            amount = total_without_label(result, image.size)
        if amount is not None:
            warning = '合计标题未识别，按合计栏小写取值'
    receipt = replace(extract_receipt(result.texts), amount=amount, amount_warning=warning)
    if crop is None and not receipt.customer and (customer := recover_customer(ocr, path, result, debug)):
        receipt = replace(receipt, customer=customer, customer_warning='客户名补识别，请核对')
    elif crop is None and receipt.customer:
        customer = recover_customer_phone_overlap(ocr, path, result, receipt.customer, debug)
        customer = reread_compressed_customer(ocr, path, result, customer, debug)
        receipt = replace(receipt, customer=customer)
    return receipt, result


def installed_memory_gb():
    """Windows 物理内存大小（GB）；取不到时返回 0，表示未知。"""
    try:
        import ctypes

        kilobytes = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes)):
            return kilobytes.value / 1024 ** 2
    except Exception:
        pass
    return 0.0


def default_worker_count():
    """并行路数随电脑配置自适应：每路单线程约占 1.5GB 内存，并留一半逻辑核给界面和系统。"""
    workers = max(1, (os.cpu_count() or 2) // 2)
    memory_gb = installed_memory_gb()
    if memory_gb:
        workers = max(1, min(workers, int((memory_gb - 4) / 1.5)))
    return workers


def image_checksum(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.digest()


class LocalReceiptRecognizer:
    """为批量处理提供本地识别结果及可选的逐图调试记录。"""

    def __init__(self, *, save_responses=False, intra_threads=1, prioritize=False):
        self.ocr = LocalOCR(intra_threads=intra_threads)
        self.save_responses = save_responses
        self.last_response = None
        self.prioritize = prioritize
        self.recent_images = OrderedDict()

    def __call__(self, path):
        self.last_response = {'engine': 'local', 'passes': []} if self.save_responses else None
        try:
            # 只对内容完全相同的图片复用 OCR。每张仍独立生成文件和记录。
            key = image_checksum(path)
            if (cached := self.recent_images.get(key)) is not None and cached[0] != path:
                self.recent_images.move_to_end(key)
                _, receipt, response = cached
                if response is not None:
                    self.last_response = {**response, 'cache_hit': True}
                return receipt
            receipt, _ = recognize_receipt(self.ocr, path, debug=self.last_response, prioritize=self.prioritize)
        except Exception as error:
            if self.last_response is not None:
                self.last_response['error'] = str(error) or type(error).__name__
            raise
        if self.last_response is not None:
            self.last_response['receipt'] = {
                'date': receipt.date, 'customer': receipt.customer, 'amount': receipt.amount,
                'amount_warning': receipt.amount_warning,
                'customer_warning': receipt.customer_warning,
            }
        self.recent_images[key] = path, receipt, self.last_response
        self.recent_images.move_to_end(key)
        if len(self.recent_images) > 32:
            self.recent_images.popitem(last=False)
        return receipt


class ParallelLocalRecognizer:
    """按工作线程数限量预读，批量仍按原顺序写文件和调试记录。"""

    def __init__(self, images, control, *, save_responses=False, prioritize=False, workers=2):
        self.images = images
        self.positions = {path: index for index, path in enumerate(images)}
        self.workers = min(workers, len(images))
        self.control = control
        self.save_responses = save_responses
        self.prioritize = prioritize
        self.last_response = None
        self.worker = local()
        self.pending = {}
        self.recent = OrderedDict()
        self.fallback = LocalReceiptRecognizer(save_responses=save_responses, prioritize=prioritize)
        self.pool = ThreadPoolExecutor(max_workers=self.workers) if self.workers > 1 else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def read(self, path):
        self.control.check()
        if not hasattr(self.worker, 'recognizer'):
            self.worker.recognizer = LocalReceiptRecognizer(save_responses=self.save_responses, prioritize=self.prioritize)
        receipt = self.worker.recognizer(path)
        return receipt, self.worker.recognizer.last_response

    def enqueue(self, path):
        try:
            key = image_checksum(path)
        except OSError:
            # 让单张识别按原规则处理读图错误，不影响上一张的输出。
            self.pending[path] = self.pool.submit(self.read, path), False
            return
        cached = key in self.recent
        if not cached:
            self.recent[key] = self.pool.submit(self.read, path)
        self.recent.move_to_end(key)
        self.pending[path] = self.recent[key], cached
        if len(self.recent) > 32:
            self.recent.popitem(last=False)

    def __call__(self, path):
        self.last_response = None
        if self.pool is not None:
            try:
                # 只预读即将处理的几个文件，跳过移除的文件且保持队列有界。
                index = self.positions[path]
                window = self.images[index:index + self.workers]
                for skipped in self.pending.keys() - set(window):
                    self.pending.pop(skipped)
                for candidate in window:
                    if candidate not in self.pending:
                        self.enqueue(candidate)
                future, cached = self.pending.pop(path)
                receipt, response = future.result()
                self.last_response = {**response, 'cache_hit': True} if cached and response is not None else response
                return receipt
            except Stopped:
                raise
            except Exception:
                self.pool.shutdown(wait=True, cancel_futures=True)
                self.pool = None
                self.pending.clear()
                self.recent.clear()
        try:
            return self.fallback(path)
        finally:
            self.last_response = self.fallback.last_response
