import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from billmind import clean_name
from local_receipt import recognize_receipt
from local_ocr import LocalOCR, LocalOCRError


class LocalOCRDialog(tk.Toplevel):
    """本地 OCR 验证页，结果只展示，不写入或重命名文件。"""

    def __init__(self, root):
        super().__init__(root)
        self.title('本地 OCR 测试')
        self.geometry('1120x760')
        self.minsize(900, 600)
        self.image_path = None
        self.original = None
        self.displayed = None
        self.photo = None
        self.selection = None
        self.drag_start = None
        self.events = queue.SimpleQueue()
        self.worker = None
        self.ocr = LocalOCR()

        toolbar = ttk.Frame(self, padding=10)
        toolbar.pack(fill='x')
        ttk.Button(toolbar, text='选择图片', command=self.choose_image).pack(side='left')
        self.recognize_button = ttk.Button(toolbar, text='整图识别', command=self.recognize)
        self.recognize_button.pack(side='left', padx=6)
        self.crop_button = ttk.Button(toolbar, text='框选金额重识别', command=self.recognize_crop)
        self.crop_button.pack(side='left')
        self.status = tk.StringVar(value='请选择一张单据图片。')
        ttk.Label(toolbar, textvariable=self.status).pack(side='left', padx=12)

        body = ttk.Panedwindow(self, orient='horizontal')
        body.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        left = ttk.Frame(body, padding=(0, 0, 8, 0))
        right = ttk.Frame(body, padding=(8, 0, 0, 0))
        body.add(left, weight=3)
        body.add(right, weight=2)
        self.canvas = tk.Canvas(left, background='#202124', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _event: self.show_image())
        self.canvas.bind('<ButtonPress-1>', self.begin_selection)
        self.canvas.bind('<B1-Motion>', self.update_selection)
        self.canvas.bind('<ButtonRelease-1>', self.end_selection)
        ttk.Label(left, text='在图片上拖动框选合计标签和金额').pack(anchor='w', pady=(6, 0))

        self.summary = tk.StringVar(value='日期：\n客户名：\n金额：\n预览：')
        ttk.Label(right, textvariable=self.summary, justify='left', anchor='w').pack(fill='x')
        self.result_text = tk.Text(right, wrap='word', height=20, state='disabled')
        self.result_text.pack(fill='both', expand=True, pady=(10, 0))
        self.protocol('WM_DELETE_WINDOW', self.destroy)
        self.after(80, self.poll)

    def choose_image(self):
        selection = filedialog.askopenfilename(
            filetypes=[('单据图片', '*.jpg *.jpeg *.png *.webp *.tif *.tiff')]
        )
        if not selection:
            return
        try:
            with Image.open(selection) as image:
                self.original = image.convert('RGB')
        except OSError:
            messagebox.showerror('本地 OCR', '无法读取这张图片。', parent=self)
            return
        self.image_path = Path(selection)
        self.selection = None
        self.summary.set('日期：\n客户名：\n金额：\n预览：')
        self.set_result('')
        self.status.set(f'已选择：{self.image_path.name}')
        self.show_image()

    def show_image(self):
        if self.original is None:
            return
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        ratio = min(width / self.original.width, height / self.original.height)
        size = (max(1, int(self.original.width * ratio)), max(1, int(self.original.height * ratio)))
        self.displayed = self.original.resize(size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(self.displayed)
        x = (width - size[0]) // 2
        y = (height - size[1]) // 2
        self.canvas.delete('all')
        self.canvas.create_image(x, y, image=self.photo, anchor='nw')
        self.image_origin = (x, y)
        self.image_scale = ratio
        if self.selection:
            self.canvas.create_rectangle(*self.selection, outline='#ffcc00', width=2)

    def begin_selection(self, event):
        if self.original is not None:
            self.drag_start = (event.x, event.y)
            self.selection = None

    def update_selection(self, event):
        if self.drag_start:
            x1, y1 = self.drag_start
            self.selection = (x1, y1, event.x, event.y)
            self.show_image()

    def end_selection(self, event):
        if self.drag_start:
            self.update_selection(event)
            self.drag_start = None

    def image_crop(self):
        if not self.selection or not self.original:
            return None
        x1, y1, x2, y2 = self.selection
        origin_x, origin_y = self.image_origin
        left = int(max(0, min(x1, x2) - origin_x) / self.image_scale)
        top = int(max(0, min(y1, y2) - origin_y) / self.image_scale)
        right = int(min(self.displayed.width, max(x1, x2) - origin_x) / self.image_scale)
        bottom = int(min(self.displayed.height, max(y1, y2) - origin_y) / self.image_scale)
        return (left, top, right, bottom) if right > left and bottom > top else None

    def recognize(self):
        self.start_recognition(None)

    def recognize_crop(self):
        crop = self.image_crop()
        if crop is None:
            messagebox.showinfo('本地 OCR', '请先在图片上框选合计标签和金额。', parent=self)
            return
        self.start_recognition(crop)

    def start_recognition(self, crop):
        if not self.image_path or self.worker and self.worker.is_alive():
            return
        path = self.image_path
        self.recognize_button.configure(state='disabled')
        self.crop_button.configure(state='disabled')
        self.status.set('识别中，请稍候…')

        def work():
            try:
                info, result = recognize_receipt(self.ocr, path, crop)
                self.events.put(('result', info, result, crop))
            except LocalOCRError as error:
                self.events.put(('error', str(error)))
            except Exception:
                self.events.put(('error', '本地 OCR 运行失败，请检查依赖和图片。'))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def poll(self):
        while not self.events.empty():
            event = self.events.get_nowait()
            if event[0] == 'error':
                self.status.set(event[1])
                messagebox.showerror('本地 OCR', event[1], parent=self)
            else:
                self.show_result(event[1], event[2], event[3])
            self.recognize_button.configure(state='normal')
            self.crop_button.configure(state='normal')
        self.after(80, self.poll)

    def show_result(self, info, result, crop):
        date = info.date or '未找到'
        customer = clean_name(info.customer) or '未找到'
        amount = info.amount or '未找到'
        preview = f'{date}{customer}￥{amount}' if info.amount is not None else f'{date}{customer}未找到金额'
        if info.customer_warning:
            customer += f'（{info.customer_warning}）'
        if info.amount_warning:
            preview += '（金额待核对）'
            amount += f'（{info.amount_warning}）'
        prefix = '框选结果' if crop else '整图结果'
        self.summary.set(f'日期：{date}\n客户名：{customer}\n金额：{amount}\n预览：{preview}')
        self.status.set(f'{prefix}完成，用时 {result.elapsed:.2f} 秒')
        self.set_result('\n'.join(f'{item.text}  [{item.score:.3f}]' for item in result.items))

    def set_result(self, text):
        self.result_text.configure(state='normal')
        self.result_text.delete('1.0', 'end')
        self.result_text.insert('1.0', text)
        self.result_text.configure(state='disabled')
