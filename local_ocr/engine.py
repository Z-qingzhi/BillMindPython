"""本地 OCR 能力。模块只负责图片识别，不包含单据业务规则。"""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter


_session_options_patched = False
_opencv_threads_configured = False
# 检测输入短边上限：默认 736，降到 640 整图约省 5-10%；若在特定模板上破坏检测质量可回调。
DET_LIMIT_SIDE_LEN = 640


@dataclass(frozen=True)
class OCRItem:
    text: str
    box: object
    score: float


@dataclass(frozen=True)
class OCRResult:
    items: tuple[OCRItem, ...]
    elapsed: float

    @property
    def texts(self):
        return [item.text for item in self.items]


class LocalOCRError(RuntimeError):
    pass


def red_ink_mask(rgb):
    r, g, b = rgb.astype('int16').transpose(2, 0, 1)
    return (r - g > 26) & (r - b > 22)


def load_backend():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ModuleNotFoundError as exc:
        raise LocalOCRError(f'本地 OCR 缺少 Python 模块：{exc.name}。') from exc
    except (ImportError, OSError) as exc:
        raise LocalOCRError(f'本地 OCR 运行库加载失败：{exc}') from exc
    return RapidOCR


_session_options_patched = False


def load_backend():
    global _session_options_patched
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ModuleNotFoundError as exc:
        raise LocalOCRError(f'本地 OCR 缺少 Python 模块：{exc.name}。') from exc
    except (ImportError, OSError) as exc:
        raise LocalOCRError(f'本地 OCR 运行库加载失败：{exc}') from exc
    # RapidOCR 1.2.3 构造模型时自行创建 SessionOptions，未暴露线程参数。
    # 一次性安装单线程会话配置并不再恢复——本程序里所有引擎都用同一配置，
    # 之后多路引擎可以同时并行加载，不必再用全局锁排队（省下约 10 秒启动等待）。
    if not _session_options_patched:
        from rapidocr_onnxruntime import utils
        factory = utils.SessionOptions

        def limited_options():
            options = factory()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
            return options

        utils.SessionOptions = limited_options
        _session_options_patched = True
    return RapidOCR


def create_backend(intra_threads=1):
    global _opencv_threads_configured
    backend = load_backend()
    # OpenCV 内部线程关掉，避免和推理线程争抢（幂等设置）。
    if not _opencv_threads_configured:
        import cv2
        cv2.setNumThreads(1)
        _opencv_threads_configured = True
    # 会话线程数已全局固定为 1；并行吞吐靠多路引擎各自独立推理实现。
    return backend(det_limit_side_len=DET_LIMIT_SIDE_LEN, det_limit_type='min', det_model_path='')


class LocalOCR:
    """RapidOCR 的懒加载封装，复制本目录即可在其他项目中调用。"""

    def __init__(self, *, intra_threads=1):
        self._engine = None
        self._lock = Lock()
        self._intra_threads = intra_threads

    def _get_engine(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = create_backend(self._intra_threads)
        return self._engine

    def recognize(self, image, crop=None, *, suppress_red=False, upscale=False):
        path = Path(image)
        if not path.is_file():
            raise LocalOCRError('图片文件不存在。')
        source = str(path)
        if crop is not None:
            try:
                from PIL import Image
                import numpy as np

                with Image.open(path) as original:
                    piece = original.convert('RGB').crop(crop)
                    if upscale:
                        # 细长条重读时放大两倍，减少低置信度末尾数字被丢弃。
                        piece = piece.resize((piece.width * 2, piece.height * 2), Image.LANCZOS)
                    rgb = np.array(piece)
                if suppress_red:
                    mask = red_ink_mask(rgb)
                    rgb[mask] = rgb[:, :, 0][mask, None]
                source = np.ascontiguousarray(rgb[:, :, ::-1])
            except (OSError, ValueError) as exc:
                raise LocalOCRError('无法读取或裁剪图片。') from exc
        result, timing = self._get_engine()(source)
        if not result:
            return OCRResult((), sum(timing or ()))
        items = tuple(
            OCRItem(str(row[1]), row[0], float(row[2]))
            for row in result
            if len(row) >= 3 and isinstance(row[1], str)
        )
        return OCRResult(items, sum(timing))

    def decode_strip(self, image, box, *, suppress_red=False):
        """按整图已定位的文字框直接送识别模型解码，绕过检测，避免长行被压扁。"""
        import numpy as np
        from PIL import Image

        with Image.open(image) as original:
            rgb = np.asarray(original.convert('RGB').crop(box))
        if suppress_red:
            rgb = rgb.copy()
            mask = red_ink_mask(rgb)
            rgb[mask] = rgb[:, :, 0][mask, None]
        engine = self._get_engine()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        texts, elapsed = engine.text_recognizer([bgr])
        corners = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
        items = tuple(
            OCRItem(str(text), corners, float(score))
            for text, score in texts
            if score >= engine.text_score
        )
        return OCRResult(items, elapsed)

    def recognize_red_channel_line(self, image, crop):
        """重读已定位的一行小写金额，用红通道弱化覆盖数字的红印。"""
        import numpy as np
        from PIL import Image

        with Image.open(image) as original:
            red = np.asarray(original.convert('RGB').crop(crop))[:, :, 0]
        source = np.repeat(red[:, :, None], 3, axis=2)
        engine = self._get_engine()
        [(text, score)], elapsed = engine.text_recognizer([source])
        height, width = red.shape
        box = [(0, 0), (width, 0), (width, height), (0, height)]
        return OCRResult((OCRItem(text, box, float(score)),) if score >= engine.text_score else (), elapsed)

    def recognize_prioritized(self, image, regions, accept):
        """优先解码指定区域的文字框，失败时复用检测和已解码结果。"""
        import numpy as np

        engine = self._get_engine()
        img = engine.load_img(str(image))
        height, width = img.shape[:2]
        if not engine.use_text_det or height <= engine.min_height or (
                engine.width_height_ratio != -1 and width / height > engine.width_height_ratio):
            return self.recognize(image), False
        boxes, elapsed = engine.text_detector(img)
        if boxes is None or len(boxes) == 0:
            return OCRResult((), elapsed), False
        boxes = engine.sorted_boxes(boxes)
        # 使用整图检测和原始坐标，避免切图时把日期、金额或同一行文字切断。
        centers = (box.mean(axis=0) / (width, height) for box in boxes)
        selected = {index for index, (x, y) in enumerate(centers)
                    if any(left <= x <= right and top <= y <= bottom
                           for left, top, right, bottom in regions)}
        if not selected or len(selected) == len(boxes):
            return self.decode_boxes(engine, img, boxes, elapsed), False

        crops = engine.get_crop_img_list(img, boxes)
        if engine.use_angle_cls:
            crops, _, duration = engine.text_cls(crops)
            elapsed += duration
        # 沿用原组的输入宽度，只把此阶段需要的文字送进模型，避免重新分组改变输入。
        recognizer = engine.text_recognizer
        ratios = [crop.shape[1] / crop.shape[0] for crop in crops]
        order = np.argsort(ratios)
        batch_size = recognizer.rec_batch_num
        groups = []
        for start in range(0, len(order), batch_size):
            group = order[start:start + batch_size]
            groups.append((group, max(ratios[index] for index in group)))
        items = {}

        def decode(*, priority):
            nonlocal elapsed
            for group, width_ratio in groups:
                indexes = [index for index in group if (index in selected) == priority]
                if not indexes:
                    continue
                batch = np.stack([recognizer.resize_norm_img(crops[i], width_ratio) for i in indexes])
                started = perf_counter()
                recognized = recognizer.postprocess_op(recognizer.session(batch)[0])
                elapsed += perf_counter() - started
                for i, (text, score) in zip(indexes, recognized):
                    if score >= engine.text_score:
                        items[i] = OCRItem(text, boxes[i].tolist(), float(score))

        decode(priority=True)
        priority = OCRResult(tuple(items[i] for i in sorted(items)), elapsed)
        if accept(priority):
            return priority, True
        decode(priority=False)
        return OCRResult(tuple(items[i] for i in sorted(items)), elapsed), False

    @staticmethod
    def decode_boxes(engine, image, boxes, elapsed):
        crops = engine.get_crop_img_list(image, boxes)
        if engine.use_angle_cls:
            crops, _, duration = engine.text_cls(crops)
            elapsed += duration
        recognized, duration = engine.text_recognizer(crops)
        boxes, recognized = engine.filter_boxes_rec_by_score(boxes, recognized)
        items = tuple(OCRItem(text, box.tolist(), float(score)) for box, (text, score) in zip(boxes, recognized))
        return OCRResult(items, elapsed + duration)
