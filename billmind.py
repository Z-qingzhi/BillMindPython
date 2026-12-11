import json
import re
import shutil
import threading
import unicodedata
from dataclasses import dataclass
from datetime import date


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}
CUSTOMER = re.compile(
    r'^(?:[0-9①-⑳【\[（(]{0,2}\s*)?'
    r'(?:客户(?:名称|姓名|名)?|客人(?:名称|姓名)?|购货单位|购买方(?:名称)?|收货人|往来单位|窖?户(?:名称)?)'
    r'(?:\s*[:,：，]\s*|\s+|$)'
)
DATE_LABEL = re.compile(r'^(?:开单|单据|开票|销售|制单|交易)?日期\s*:?\s*')
DATE = re.compile(r'(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})(?:日)?')
OCR_DATE_PREFIX = re.compile(r'(20\d{2})\s*[-/.:年]\s*(\d{1,2})\s*[-/.:月]\s*(\d{2}|\d(?!\d))')
TOTAL = re.compile(r'价税合计|实收金额|应收金额|应付金额|合计金额|总金额|金额合计|总计|合计|小写')
OTHER = re.compile(r'^(?:联系[人电话地址]*|电话|手机|地址|结算方式|日期|开单日期|单号)\s*:')
NUMERIC = r'[0-9]+(?:,[0-9]{3})*(?:\.[0-9]{1,2})?'
CURRENCY = re.compile(rf'¥\s*({NUMERIC})(?![\d.,])')
LABELED = re.compile(rf'[ (小写人民币)]*[: ]*({NUMERIC})\s*(?:元)?')
STANDALONE = re.compile(rf'¥\s*({NUMERIC})\s*(?:元)?')
DIGITS = '零壹贰叁肆伍陆柒捌玖'
# 大写金额在票面上字号小，OCR 常把柒捌贰壹等少用字读成形近的常用字（柒→架/柴/荣/染，
# 捌→撕/摄/拥，贰→式/赋，壹→登，整→警）。金额大写的字符集是封闭的，这些字不可能合法出现，
# 在解析前统一映射回目标字；结构校验和小写金额一致性仍然生效。
UPPER_MISREADS = str.maketrans({
    '参': '叁', '柴': '柒', '架': '柒', '荣': '柒', '染': '柒',
    '撕': '捌', '摄': '捌', '拥': '捌', '式': '贰', '赋': '贰',
    '登': '壹', '警': '整', '升': '仟',
})
SMALL_UNITS = {'拾': 10, '佰': 100, '仟': 1000}
UPPER_AMOUNT = re.compile(rf'([{DIGITS}拾佰仟万亿]+)[元圆圓](?:整|正|(?:([{DIGITS}])角)?零?(?:([{DIGITS}])分)?)$')


@dataclass(frozen=True)
class Receipt:
    customer: str = ''
    date: str = ''
    amount: str | None = None
    amount_warning: str = ''
    customer_warning: str = ''


def normalized_date(line, *, labeled=False):
    # 日期字段允许 OCR 把分隔符读成冒号，截取年月日并忽略紧随其后的时间。
    match = OCR_DATE_PREFIX.match(line) if labeled else None
    if match is None:
        match = DATE.search(line)
    if match:
        try:
            return date(*map(int, match.groups())).isoformat()
        except ValueError:
            pass
    return ''


def normalized_amount(value):
    whole, _, fraction = value.replace(',', '').partition('.')
    whole = whole.lstrip('0') or '0'
    fraction = fraction.rstrip('0')
    return f'{whole}.{fraction}' if fraction else whole


def uppercase_amount(line):
    # 兼容单据 OCR 把金额大写读成形近字（参/柴/架/式 等），解析前先归位。
    match = UPPER_AMOUNT.search(line.translate(UPPER_MISREADS))
    if not match:
        return None
    text, tenths, hundredths = match.groups()
    total = section = digit = 0
    for char in text:
        if char in DIGITS:
            digit = DIGITS.index(char)
        elif char in SMALL_UNITS:
            section += (digit or 1) * SMALL_UNITS[char]
            digit = 0
        elif char == '万':
            total += (section + digit) * 10_000
            section = digit = 0
        else:
            total = (total + section + digit) * 100_000_000
            section = digit = 0
    return normalized_amount(f'{total + section + digit}.{DIGITS.index(tenths or "零")}{DIGITS.index(hundredths or "零")}')


def extract_amount(lines):
    totals = [(line, match) for line in lines if (match := TOTAL.search(line))]
    for line, label in totals:
        match = CURRENCY.search(line) or LABELED.fullmatch(line[label.end():])
        if match:
            return normalized_amount(match[1])
    index = next((index for index, line in enumerate(lines) if re.search(r'合计金额|价税合计|金额合计|大写', line)), -1)
    standalone = [match for line in lines if (match := STANDALONE.fullmatch(line))]
    if index >= 0:
        for line in lines[index + 1:index + 3]:
            if match := STANDALONE.fullmatch(line):
                return normalized_amount(match[1])
    if len(standalone) == 1:
        return normalized_amount(standalone[0][1])
    for line in [line for line, _ in totals] + lines:
        if (amount := uppercase_amount(line)) is not None:
            return amount
    return None


def extract_receipt(raw_lines):
    lines = [line for raw in raw_lines if (line := unicodedata.normalize('NFKC', raw).strip())] + ['']
    customer = labeled_date = ''
    for index, line in enumerate(lines[:-1]):
        if match := CUSTOMER.match(line):
            following = lines[index + 1]
            value = line[match.end():] or ('' if OTHER.match(following) else following)
            value = re.split(r'(?:联系人|联系电话|电话|地址)\s*:', value.strip(), maxsplit=1)[0].strip()
            value = re.sub(r'\s*1[3-9]\d{9}.*$', '', value)
            customer = re.sub(r'(皮具|皮革|公司|商行|工厂|门市|制品厂)\s*[㐀-鿿]{1,2}(?:先生|女士|生|[A-Z])$', r'\1', value).strip()
            break
    for index, line in enumerate(lines[:-1]):
        if match := DATE_LABEL.match(line):
            labeled_date = normalized_date(line[match.end():] or lines[index + 1], labeled=True)
            break
    dates = {value for line in lines if (value := normalized_date(line))}
    return Receipt(customer if any(char.isalpha() for char in customer) else '',
                   labeled_date or (dates.pop() if len(dates) == 1 else ''), extract_amount(lines))


class Stopped(Exception):
    pass


class BatchControl:
    def __init__(self):
        self.stopped = threading.Event()
        self.paused = threading.Event()

    def check(self):
        if self.stopped.is_set():
            raise Stopped()

    def delay(self, seconds):
        if self.stopped.wait(max(0, seconds)):
            raise Stopped()

    def wait(self):
        while self.paused.is_set():
            self.delay(0.1)
        self.check()


def clean_name(name):
    return ' '.join(re.sub(r'[<>:"/\\|?*\x00-\x1f]', ' ', name).split()).rstrip('. ')


def copy_unique(source, output, base, numbers):
    key = (base + source.suffix).casefold()
    number = numbers.get(key, 1)
    with source.open('rb') as original:
        while True:
            suffix = f' {number}' if number > 1 else ''
            target = output / f'{base}{suffix}{source.suffix}'
            try:
                destination = target.open('xb')
                break
            except FileExistsError:
                number += 1
        try:
            with destination:
                shutil.copyfileobj(original, destination)
        except OSError:
            target.unlink(missing_ok=True)
            raise
    numbers[key] = number + 1
    return target.name


def run_batch(images, output, control, recognize, notify, *, start_index=0, save_responses=False):
    output.mkdir(parents=True, exist_ok=True)
    numbers = {}
    for index, source in enumerate(images, start=start_index):
        error = name = ocr_text = ''
        base = None
        try:
            control.wait()
            notify('current', source.name)
            if not source.is_file():
                raise ValueError('源图片已移除')
            try:
                lines = recognize(source)
            finally:
                if save_responses:
                    response = getattr(recognize, 'last_response', None)
                    if response is not None:
                        ocr_text = json.dumps(response, ensure_ascii=False, indent=2)
            info = lines if isinstance(lines, Receipt) else extract_receipt(lines)
            customer = clean_name(info.customer)[:100]
            missing = [label for label, absent in [('日期', not info.date), ('客户名', not customer), ('金额', info.amount is None)] if absent]
            if info.amount_warning:
                missing.append(info.amount_warning)
            if info.customer_warning:
                missing.append(info.customer_warning)
            if missing:
                error = '需核对：' + '、'.join(missing)
            date_part = info.date or f'未找到日期({index})'
            customer_part = customer or f'未找到客户({index})'
            amount_part = f'￥{info.amount}' if info.amount is not None else f'未找到金额（带￥符号）({index})'
            if info.amount_warning:
                amount_part += '（金额待核对）'
            base = f'{date_part}{customer_part}{amount_part}'
        except Stopped:
            return '已停止'
        except (ValueError, OSError) as exc:
            error = str(exc)
        except Exception:
            error = '识别当前图片时遇到异常'
        if control.stopped.is_set():
            return '已停止'
        try:
            name = copy_unique(source, output, base or f'重命名失败-{clean_name(source.stem)[:130]}', numbers)
        except OSError as exc:
            error = '，'.join(filter(None, (error, f'复制失败（{exc.strerror or "文件错误"}）')))
        if ocr_text:
            try:
                with (output / 'OCR接口响应.txt').open('a', encoding='utf-8') as report:
                    report.write(f'===== {source.name} → {name or "无输出文件"} =====\n{ocr_text}\n\n')
            except OSError:
                error = '，'.join(filter(None, (error, '接口响应未能保存，仍可复制')))
        notify('result', (source, name, error, ocr_text))
    return ''
