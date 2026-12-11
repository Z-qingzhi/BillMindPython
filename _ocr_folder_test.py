from pathlib import Path
import time
from local_ocr import LocalOCR
from billmind import extract_receipt

p = Path(r'D:\办公\曾之清\单据重命名\未付款红单')
ocr = LocalOCR()
files = sorted(p.iterdir())[:5]
for f in files:
    if f.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}:
        continue
    started = time.perf_counter()
    result = ocr.recognize(f)
    receipt = extract_receipt(result.texts)
    print(f.name, round(time.perf_counter() - started, 2), len(result.items), receipt, flush=True)
