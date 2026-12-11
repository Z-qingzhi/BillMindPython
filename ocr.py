import base64
import io
import json
import sys
import time
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

BASE_URL = 'https://aip.baidubce.com'
EXPIRED = {110, 111}
EXHAUSTED = {6, 17, 19}
THROTTLED = {4, 18}


@dataclass(frozen=True)
class Account:
    name: str
    api_key: str = field(repr=False)
    secret_key: str = field(repr=False)


def load_accounts(config=None):
    if config is None:
        location = Path(__file__).resolve().parent
        config = (location if getattr(sys, 'frozen', False) else location.parent / 'BillMind') / 'private' / 'ocr-accounts.json'
    return parse_accounts(json.loads(config.read_text(encoding='utf-8-sig')), allow_empty=False)


def parse_accounts(rows, *, allow_empty):
    fields = ('name', 'apiKey', 'secretKey')
    if not isinstance(rows, list) or (not rows and not allow_empty) or any(
        not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip() for key in fields)
        for row in rows
    ):
        raise ValueError('OCR 账号配置格式错误')
    if len({row['apiKey'] for row in rows}) != len(rows):
        raise ValueError('API Key 不能重复')
    return tuple(Account(*(row[key] for key in fields)) for row in rows)


class AccountError(Exception):
    pass


class TemporaryError(Exception):
    pass


class ThrottledError(TemporaryError):
    pass


def request(path, body):
    try:
        with urlopen(Request(BASE_URL + path, data=body), timeout=25) as response:
            result = json.load(response)
    except HTTPError as exc:
        with exc:
            if exc.code == 429:
                raise ThrottledError('百度 OCR 限流（HTTP 429）') from None
            if exc.code >= 500:
                raise TemporaryError(f'百度 OCR 暂时不可用（HTTP {exc.code}）') from None
            try:
                result = json.load(exc)
            except (OSError, ValueError, HTTPException):
                raise TemporaryError('百度 OCR 返回异常') from None
    except (OSError, ValueError, HTTPException):
        raise TemporaryError('连接百度 OCR 失败、请求超时或响应异常') from None
    if not isinstance(result, dict):
        raise TemporaryError('百度 OCR 返回异常')
    return result


def image_body(path):
    limit = 9_500_000

    def encode(data):
        return urlencode({'image': base64.b64encode(data), 'detect_direction': 'true'}).encode('ascii')

    try:
        with Image.open(path) as image:
            width, height = image.size
            if width * height > 35_000_000 or min(width, height) < 15:
                raise ValueError()
            if image.format in {'JPEG', 'PNG'} and max(width, height) <= 4096 and path.stat().st_size <= 5_000_000:
                original = encode(path.read_bytes())
                if len(original) <= limit:
                    return original
            converted = ImageOps.exif_transpose(image).convert('RGBA')
            converted.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
            white = Image.new('RGB', converted.size, 'white')
            white.paste(converted, mask=converted.getchannel('A'))
            with io.BytesIO() as buffer:
                white.save(buffer, 'JPEG', quality=87)
                body = encode(buffer.getvalue())
            if len(body) <= limit:
                return body
    except (OSError, ValueError, Image.DecompressionBombError):
        pass
    raise ValueError('无法读取图片，或图片尺寸超出范围')


class Recognizer:
    def __init__(self, accounts, control, on_account, send=request, interval=1.05):
        self.accounts = list(accounts)
        self.control = control
        self.on_account = on_account
        self.send = send
        self.interval = interval
        self.account = None
        self.unavailable = []
        self.last_response = None
        self.token = ''
        self.expires = self.next_request = 0

    def token_for(self):
        if self.token and time.monotonic() < self.expires:
            return self.token
        account = self.account
        body = urlencode({'grant_type': 'client_credentials', 'client_id': account.api_key,
                          'client_secret': account.secret_key}).encode('ascii')
        result = self.send('/oauth/2.0/token', body)
        self.control.check()
        self.token = result.get('access_token')
        if not isinstance(self.token, str) or not self.token:
            raise AccountError('鉴权失败，请检查 API Key 和 Secret Key')
        lifetime = result.get('expires_in', 0)
        self.expires = time.monotonic() + max(0, lifetime - 60) if isinstance(lifetime, (int, float)) else 0
        return self.token

    def recognize(self, body):
        refreshed = False
        attempts = 0
        while True:
            self.control.check()
            try:
                token = self.token_for()
                self.control.delay(self.next_request - time.monotonic())
                self.next_request = time.monotonic() + self.interval
                query = urlencode({'access_token': token})
                result = self.send('/rest/2.0/ocr/v1/accurate_basic?' + query, body)
                self.last_response = result
                self.control.check()
                code = result.get('error_code')
                if code is not None and not isinstance(code, int):
                    raise TemporaryError('百度 OCR 返回异常')
                if code in EXPIRED and not refreshed:
                    refreshed = True
                    self.token = ''
                    continue
                if code in EXPIRED or code in EXHAUSTED:
                    reason = 'OCR 额度已用完' if code in {17, 19} else 'OCR 鉴权失败或没有接口权限'
                    raise AccountError(f'{reason}（{code}）')
                if code in THROTTLED:
                    raise ThrottledError(f'百度 OCR 限流（{code}）')
                if code == 282000:
                    raise TemporaryError(f'百度 OCR 服务异常（{code}）')
                if code:
                    raise ValueError(f'百度 OCR 识别失败（{code}）')
                rows = result.get('words_result')
                if not isinstance(rows, list):
                    raise TemporaryError('百度 OCR 返回异常')
                return [row['words'] for row in rows if isinstance(row, dict) and isinstance(row.get('words'), str)]
            except TemporaryError:
                if attempts >= 2:
                    raise
                self.control.delay(2 ** attempts)
                attempts += 1

    def __call__(self, path):
        self.last_response = None
        self.control.check()
        candidates = sorted(self.accounts, key=lambda account: account != self.account)
        if not candidates:
            raise ValueError('没有可用的 OCR 账号，请补充额度或添加账号。' + '，'.join(self.unavailable))
        body = image_body(path)
        throttled = []
        for account in candidates:
            if self.account != account:
                self.account = account
                self.token = ''
                self.on_account(account.name)
            try:
                return self.recognize(body)
            except AccountError as exc:
                self.unavailable.append(f'{account.name}：{exc}')
                self.accounts.remove(account)
            except ThrottledError as exc:
                throttled.append(f'{account.name}：{exc}')
            except TemporaryError as exc:
                raise ValueError(str(exc)) from None
        if throttled:
            raise ValueError('本张图片重试后仍遇到 OCR 限流。' + '，'.join(throttled))
        raise ValueError('没有可用的 OCR 账号，请补充额度或添加账号。' + '，'.join(self.unavailable))
