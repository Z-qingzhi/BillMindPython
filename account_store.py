import ctypes
import json
import os
from ctypes import wintypes
from pathlib import Path
from tempfile import NamedTemporaryFile

from ocr import parse_accounts


SETTINGS = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'BillMindPython' / 'additional-accounts.bin'


class DataBlob(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('data', ctypes.c_void_p)]


def transform(data, *, decrypt):
    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    operation.argtypes = (ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob))
    operation.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = (ctypes.c_void_p,)
    kernel.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(data)
    source = DataBlob(len(data), ctypes.addressof(buffer))
    result = DataBlob()
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel.LocalFree(result.data)


def load_additional_accounts(presets):
    try:
        encrypted = SETTINGS.read_bytes()
    except FileNotFoundError:
        return ()
    accounts = parse_accounts(json.loads(transform(encrypted, decrypt=True)), allow_empty=True)
    preset_keys = {account.api_key for account in presets}
    return tuple(account for account in accounts if account.api_key not in preset_keys)


def save_additional_accounts(presets, accounts):
    rows = [{'name': account.name, 'apiKey': account.api_key, 'secretKey': account.secret_key} for account in accounts]
    accounts = parse_accounts(rows, allow_empty=True)
    if {account.api_key for account in presets} & {account.api_key for account in accounts}:
        raise ValueError('新增账号的 API Key 不能与预置账号重复')
    encrypted = transform(json.dumps(rows, ensure_ascii=False).encode('utf-8'), decrypt=False)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=SETTINGS.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(encrypted)
        temporary.replace(SETTINGS)
    finally:
        temporary.unlink(missing_ok=True)
