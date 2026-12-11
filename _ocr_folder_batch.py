from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import os
import time

ROOT = Path(r'D:\办公\曾之清\单据重命名\未付款红单')
OUT = Path('_ocr_folder_report.jsonl')
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}
_ocr = None

def init_worker():
    global _ocr
    from local_ocr import LocalOCR
    _ocr = LocalOCR()

def one(path_str):
    from billmind import extract_receipt
    path = Path(path_str)
    started = time.perf_counter()
    try:
        result = _ocr.recognize(path)
        receipt = extract_receipt(result.texts)
        return {
            'name': path.name,
            'amount': receipt.amount,
            'date': receipt.date,
            'customer': receipt.customer,
            'item_count': len(result.items),
            'elapsed': round(time.perf_counter() - started, 2),
            'texts': result.texts,
            'error': '',
        }
    except Exception as exc:
        return {'name': path.name, 'amount': None, 'date': '', 'customer': '',
                'item_count': 0, 'elapsed': round(time.perf_counter() - started, 2),
                'texts': [], 'error': f'{type(exc).__name__}: {exc}'}

if __name__ == '__main__':
    files = sorted(str(p) for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    existing = set()
    if OUT.exists():
        for line in OUT.read_text(encoding='utf-8').splitlines():
            try:
                existing.add(json.loads(line)['name'])
            except (ValueError, KeyError):
                pass
    files = [p for p in files if Path(p).name not in existing]
    workers = 2
    started = time.perf_counter()
    done = 0
    with OUT.open('a', encoding='utf-8') as fp:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
            futures = [pool.submit(one, p) for p in files]
            for future in as_completed(futures):
                row = future.result()
                fp.write(json.dumps(row, ensure_ascii=False) + '\n')
                fp.flush()
                done += 1
                if done % 25 == 0 or done == len(files):
                    print(f'{done}/{len(files)}', flush=True)
    print(f'completed {len(files)} in {time.perf_counter()-started:.1f}s with {workers} workers', flush=True)
