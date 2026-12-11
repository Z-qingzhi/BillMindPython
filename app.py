import os
import queue
import re
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from time import monotonic
from tkinter import filedialog, font, messagebox, simpledialog, ttk

from account_store import load_additional_accounts, save_additional_accounts
from billmind import BatchControl, IMAGE_EXTENSIONS, run_batch
from ocr import Account, Recognizer, load_accounts
from local_ocr.engine import LocalOCRError, load_backend
from local_ocr_dialog import LocalOCRDialog
from local_receipt import ParallelLocalRecognizer, default_worker_count


RENAME_ACTION = '［修改文件名］'
COPY_ACTION = '［复制识别记录］'
ACTION_GAP = '  '
INVALID_FILE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]|^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)', re.I)


def desktop():
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders') as key:
            directory, _ = winreg.QueryValueEx(key, 'Desktop')
        return Path(os.path.expandvars(directory))
    except OSError:
        return Path.home() / 'Desktop'


class AccountDialog(tk.Toplevel):
    def __init__(self, root, presets, additional):
        super().__init__(root)
        self.title('百度 OCR 账号')
        self.transient(root)
        self.presets = presets
        self.accounts = list(additional)
        self.saved = None
        content = ttk.Frame(self, padding=12)
        content.pack(fill='both', expand=True)
        ttk.Label(content, text='额度用完时按列表顺序切换。编辑已保存的账号时，密钥留空会保留原值。',
                  wraplength=450).grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 8))
        fixed = ttk.Frame(content)
        fixed.grid(row=1, column=0, columnspan=3, sticky='ew')
        for account in presets:
            line = ttk.Frame(fixed, relief='ridge', padding=(8, 5))
            line.pack(fill='x', pady=(0, 4))
            ttk.Label(line, text=account.name).pack(side='left')
            ttk.Label(line, text='默认账号').pack(side='right')
        self.custom_label = ttk.Label(content, text='新增账号')
        self.custom_label.grid(row=2, column=0, columnspan=3, sticky='w')
        self.rows = tk.Listbox(content, height=5, exportselection=False)
        self.rows.grid(row=3, column=0, columnspan=3, sticky='ew', pady=6)
        self.rows.bind('<<ListboxSelect>>', self.select)
        self.entries = []
        self.editor = []
        for row, label in enumerate(('账号名称', 'API Key', 'Secret Key'), 4):
            caption = ttk.Label(content, text=label)
            caption.grid(row=row, column=0, sticky='w', pady=3)
            entry = ttk.Entry(content, width=40, show='*' if row > 4 else '')
            entry.grid(row=row, column=1, columnspan=2, sticky='ew', pady=3)
            self.entries.append(entry)
            self.editor.extend((caption, entry))
        ttk.Button(content, text='添加账号', command=self.clear_selection).grid(row=8, column=0, padx=4, pady=8)
        apply_button = ttk.Button(content, text='添加 / 更新', command=self.upsert)
        apply_button.grid(row=8, column=1, padx=4)
        self.editor.append(apply_button)
        self.remove_button = ttk.Button(content, text='移除选中账号', command=self.remove)
        self.remove_button.grid(row=8, column=2, padx=4)
        ttk.Button(content, text='取消', command=self.destroy).grid(row=9, column=1, padx=4, pady=6, sticky='e')
        ttk.Button(content, text='保存账号', command=self.save).grid(row=9, column=2, padx=4, pady=6, sticky='e')
        self.refresh()
        self.grab_set()

    def select(self, _event=None):
        for entry in self.entries:
            entry.delete(0, 'end')
        selection = self.rows.curselection()
        self.show_editor(bool(selection))
        self.remove_button.configure(state='normal' if selection else 'disabled')
        if selection:
            self.entries[0].insert(0, self.accounts[selection[0]].name)

    def show_editor(self, visible):
        for widget in self.editor:
            widget.grid() if visible else widget.grid_remove()

    def refresh(self, index=None):
        self.rows.delete(0, 'end')
        for account in self.accounts:
            self.rows.insert('end', account.name)
        for widget in (self.rows, self.custom_label, self.remove_button):
            widget.grid() if self.accounts else widget.grid_remove()
        if index is not None:
            self.rows.selection_set(index)
        self.select()

    def clear_selection(self):
        self.rows.selection_clear(0, 'end')
        self.select()
        self.show_editor(True)
        self.entries[0].focus_set()

    def upsert(self):
        name, api_key, secret_key = (entry.get().strip() for entry in self.entries)
        selection = self.rows.curselection()
        index = selection[0] if selection else len(self.accounts)
        if selection:
            previous = self.accounts[index]
            api_key = api_key or previous.api_key
            secret_key = secret_key or previous.secret_key
        if not all((name, api_key, secret_key)):
            messagebox.showwarning('账号设置', '请填写账号名称、API Key 和 Secret Key。', parent=self)
            return False
        existing = [*self.presets, *self.accounts[:index], *self.accounts[index + 1:]]
        if any(account.api_key == api_key for account in existing):
            messagebox.showwarning('账号设置', 'API Key 不能与预置账号或其他新增账号重复。', parent=self)
            return False
        self.accounts[index:index + 1] = [Account(name, api_key, secret_key)]
        self.refresh(index)
        return True

    def remove(self):
        if selection := self.rows.curselection():
            self.accounts.pop(selection[0])
            self.refresh()

    def save(self):
        if any(entry.get().strip() for entry in self.entries) and not self.upsert():
            return
        try:
            save_additional_accounts(self.presets, self.accounts)
        except OSError:
            messagebox.showerror('账号设置', '无法加密保存新增账号，请检查 Windows 用户配置。', parent=self)
            return
        except ValueError as error:
            messagebox.showerror('账号设置', str(error), parent=self)
            return
        self.saved = tuple(self.accounts)
        self.destroy()


class RenameDialog(simpledialog.Dialog):
    def __init__(self, parent, initial, suffix):
        self.initial = initial
        self.suffix = suffix
        super().__init__(parent, title='修改文件名')

    def body(self, master):
        self.content = master
        ttk.Label(master, text=f'输入新文件名，扩展名 {self.suffix} 会自动保留。').pack(anchor='w', pady=(0, 6))
        editor_frame = ttk.Frame(master)
        editor_frame.pack(fill='both', expand=True)
        self.editor = tk.Text(editor_frame, width=76, height=4, wrap='char',
                              font='TkDefaultFont', undo=True, padx=8, pady=6)
        scrollbar = ttk.Scrollbar(editor_frame, orient='vertical', command=self.editor.yview)
        self.editor.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.editor.pack(side='left', fill='both', expand=True)
        self.editor.insert('1.0', self.initial)
        self.editor.mark_set('insert', '1.0')
        # 文件名只是一行数据，换行仅用于显示，回车用于保存。
        self.editor.bind('<Return>', self.save_from_keyboard)
        return self.editor

    def buttonbox(self):
        self.content.pack_configure(fill='both', expand=True)
        box = ttk.Frame(self, padding=(10, 4, 10, 10))
        box.pack(fill='x')
        ttk.Button(box, text='取消', command=self.cancel).pack(side='right')
        ttk.Button(box, text='保存', command=self.ok).pack(side='right', padx=(0, 8))
        self.bind('<Escape>', self.cancel)
        self.minsize(640, 155)

    def save_from_keyboard(self, event):
        self.ok(event)
        return 'break'

    def apply(self):
        self.result = self.editor.get('1.0', 'end-1c')


class App:
    def __init__(self, root):
        self.root = root
        root.title('BillMind · 单据识别与批量重命名')
        root.geometry('900x570')
        root.minsize(780, 420)
        self.local_ocr_dialog = None
        menu = tk.Menu(root)
        tools_menu = tk.Menu(menu, tearoff=False)
        tools_menu.add_command(label='本地 OCR 测试', command=self.open_local_ocr)
        menu.add_cascade(label='工具', menu=tools_menu)
        root.configure(menu=menu)
        self.control = None
        self.events = queue.SimpleQueue()
        self.images = {}
        self.results = {}
        self.output_files = {}
        self.ocr_texts = {}
        self.show_responses = tk.BooleanVar(master=root, value=False)
        self.use_local_ocr = tk.BooleanVar(master=root, value=False)
        self.presets = ()
        self.additional_accounts = ()
        self.latest_output = None
        self.output = tk.StringVar()
        self.details = tk.StringVar(value='就绪')
        self.batch_started = None
        self.batch_elapsed = 0.0
        self.elapsed_text = tk.StringVar(master=root, value='用时 00:00:00')
        self.estimate_text = tk.StringVar(master=root, value='')
        self.pause_started = None
        self.pause_total = 0.0
        content = ttk.Frame(root, padding=14)
        content.pack(fill='both', expand=True)
        toolbar = ttk.Frame(content)
        toolbar.pack(fill='x')
        self.idle_buttons = []
        self.account_button = ttk.Button(toolbar, command=self.edit_accounts)
        self.account_button.pack(side='right')
        for label, command in [('添加图片', self.choose_images), ('选择文件夹', self.choose_folder), ('清空', self.clear),
                               ('选择输出位置', self.choose_output), ('恢复默认', lambda: self.output.set(''))]:
            button = ttk.Button(toolbar, text=label, command=command)
            button.pack(side='left', padx=(0, 4))
            self.idle_buttons.append(button)
        ttk.Label(content, text='默认输出：桌面的「单据重命名-时间」文件夹').pack(anchor='w', pady=(8, 0))
        ttk.Entry(content, textvariable=self.output, state='readonly').pack(fill='x', pady=(0, 8))
        table = ttk.Frame(content)
        table.pack(fill='both', expand=True)
        self.rows = ttk.Treeview(table, columns=('original', 'output', 'status', 'actions'), show='headings')
        for column, title, width in [('original', '原文件名', 150), ('output', '输出文件（双击打开）', 215), ('status', '状态', 135)]:
            self.rows.heading(column, text=title)
            self.rows.column(column, width=width, minwidth=120)
        self.rows.heading('actions', text='操作')
        tree_font = ttk.Style(root).lookup('Treeview', 'font') or 'TkDefaultFont'
        self.action_font = font.Font(root=root, font=tree_font)
        self.rows.column('actions', width=self.action_font.measure(RENAME_ACTION + ACTION_GAP + COPY_ACTION) + 16,
                         stretch=False, anchor='w')
        self.rows.bind('<ButtonRelease-1>', self.on_result_click)
        self.rows.bind('<Double-Button-1>', self.on_result_double_click)
        self.rows.bind('<Control-c>', lambda event: self.copy_ocr(self.rows.focus()))
        scrollbar = ttk.Scrollbar(table, orient='vertical', command=self.rows.yview)
        self.rows.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.rows.pack(side='left', fill='both', expand=True)
        self.progress = ttk.Progressbar(content, maximum=1)
        self.progress.pack(fill='x', pady=(10, 4))
        status_line = ttk.Frame(content)
        status_line.pack(fill='x')
        ttk.Label(status_line, textvariable=self.elapsed_text).pack(side='right', padx=(8, 0))
        ttk.Label(status_line, textvariable=self.estimate_text).pack(side='right')
        ttk.Label(status_line, textvariable=self.details, wraplength=660).pack(side='left')
        actions = ttk.Frame(content)
        actions.pack(fill='x', pady=(6, 0))
        self.start_button = ttk.Button(actions, text='开始重命名', command=self.start)
        self.start_button.pack(side='left')
        self.pause_button = ttk.Button(actions, text='暂停', command=self.pause)
        self.pause_button.pack(side='left', padx=4)
        self.stop_button = ttk.Button(actions, text='停止', command=self.stop)
        self.stop_button.pack(side='left')
        # 勾选后当前批次走本地 OCR，无需百度账号。
        local_toggle = ttk.Checkbutton(actions, text='使用本地 OCR',
                                       variable=self.use_local_ocr, command=self.on_ocr_mode_changed)
        local_toggle.pack(side='left', padx=(10, 0))
        self.idle_buttons.append(local_toggle)
        self.response_toggle = ttk.Checkbutton(actions, text='记录接口响应（调试）',
                                          variable=self.show_responses, command=self.refresh_row_actions)
        self.response_toggle.pack(side='left', padx=(10, 0))
        self.open_button = ttk.Button(actions, text='打开输出文件夹', command=self.open_output)
        self.open_button.pack(side='right')
        try:
            self.presets = load_accounts()
        except (OSError, ValueError):
            self.details.set('预置 OCR 账号无法读取，请联系发包人员。')
        if self.presets:
            try:
                self.additional_accounts = load_additional_accounts(self.presets)
            except (OSError, ValueError):
                self.details.set('无法读取新增 OCR 账号，仍可使用预置账号。')
        self.sync_buttons()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(60, self.poll)

    def sync_buttons(self):
        running = self.control is not None
        for button in self.idle_buttons:
            button.configure(state='disabled' if running else 'normal')
        count = len(self.presets) + len(self.additional_accounts)
        self.account_button.configure(state='normal' if not running and self.presets else 'disabled',
                                      text=f'OCR 账号设置（{count}）')
        self.response_toggle.configure(state='disabled' if running else 'normal')
        self.start_button.configure(state='normal' if not running and self.images and (self.presets or self.use_local_ocr.get()) else 'disabled',
                                    text='继续未处理' if self.latest_output and len(self.results) < len(self.images) else '开始重命名')
        self.stop_button.configure(state='normal' if running else 'disabled')
        self.pause_button.configure(state='normal' if running else 'disabled', text='暂停')
        self.open_button.configure(state='normal' if self.latest_output else 'disabled')

    def on_ocr_mode_changed(self):
        self.details.set('本地 OCR 已选中。' if self.use_local_ocr.get() else
                         '就绪' if self.presets else '预置 OCR 账号无法读取，请联系发包人员。')
        self.sync_buttons()
        self.refresh_estimate()

    def open_local_ocr(self):
        if self.local_ocr_dialog is not None and self.local_ocr_dialog.winfo_exists():
            self.local_ocr_dialog.deiconify()
            self.local_ocr_dialog.lift()
            return
        self.local_ocr_dialog = LocalOCRDialog(self.root)

    def choose_images(self):
        selection = filedialog.askopenfilenames(filetypes=[('单据图片', ' '.join(f'*{ext}' for ext in sorted(IMAGE_EXTENSIONS)))])
        self.add_images(map(Path, selection))

    def choose_folder(self):
        if folder := filedialog.askdirectory():
            try:
                paths = sorted(Path(folder).iterdir(), key=lambda path: path.name.casefold())
                self.add_images(path for path in paths if path.is_file())
            except OSError:
                messagebox.showerror('选择文件夹', '无法读取此文件夹。')

    def add_images(self, paths):
        previous = len(self.images)
        for path in paths:
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                path = path.resolve()
                if path not in self.images:
                    self.images[path] = self.rows.insert('', 'end', values=(path.name, '', '待处理'))
        if len(self.images) != previous:
            self.reset_results()
            if self.presets or self.use_local_ocr.get():
                self.details.set(f'已选择 {len(self.images)} 张图片')
            else:
                self.details.set('预置 OCR 账号无法读取，请联系发包人员。')

    def clear(self):
        self.rows.delete(*self.rows.get_children())
        self.images.clear()
        self.reset_results()
        self.on_ocr_mode_changed()

    def reset_results(self):
        self.results.clear()
        self.output_files.clear()
        self.ocr_texts.clear()
        self.latest_output = None
        self.batch_started = None
        self.batch_elapsed = 0.0
        self.pause_started = None
        self.pause_total = 0.0
        self.refresh_elapsed()
        self.refresh_estimate()
        self.progress.configure(maximum=max(1, len(self.images)), value=0)
        for path, row in self.images.items():
            self.rows.item(row, values=(path.name, '', '待处理'))
        self.sync_buttons()

    def choose_output(self):
        if selected := filedialog.askdirectory():
            self.output.set(selected)

    def row_actions(self, row):
        actions = []
        if row in self.output_files:
            actions.append(RENAME_ACTION)
        if self.show_responses.get() and row in self.ocr_texts:
            actions.append(COPY_ACTION)
        return actions

    def refresh_row_actions(self):
        for row in self.rows.get_children():
            self.rows.set(row, 'actions', ACTION_GAP.join(self.row_actions(row)))

    def on_result_click(self, event):
        if self.rows.identify_region(event.x, event.y) != 'cell' or self.rows.identify_column(event.x) != '#4':
            return
        row = self.rows.identify_row(event.y)
        left = self.rows.bbox(row, 'actions')[0] + 3
        # Treeview 不支持在单元格嵌入控件，按文字区间分发两个行操作。
        for action in self.row_actions(row):
            right = left + self.action_font.measure(action)
            if left <= event.x < right:
                if action == RENAME_ACTION:
                    self.rename_result_file(row)
                else:
                    self.copy_ocr(row)
                return
            left = right + self.action_font.measure(ACTION_GAP)

    def rename_result_file(self, row):
        if self.control is not None:
            self.details.set('请在处理结束或停止后修改文件名。')
            return
        path = self.output_files.get(row)
        if path is None:
            return
        initial = path.stem
        while True:
            value = RenameDialog(self.root, initial, path.suffix).result
            if value is None or value == path.stem:
                return
            initial = value
            if not value.strip() or value.endswith((' ', '.')) or INVALID_FILE_NAME.search(value):
                messagebox.showerror('修改文件名', '文件名含有 Windows 不支持的字符或名称，请重新输入。', parent=self.root)
                continue
            target = path.with_name(value + path.suffix)
            try:
                # Windows rename 不会覆盖目标，预检查也能提示已有文件或目录。
                if os.path.lexists(target):
                    raise FileExistsError
                path.rename(target)
            except FileExistsError:
                messagebox.showerror('修改文件名', '已有同名文件，请换一个名称。', parent=self.root)
                continue
            except FileNotFoundError:
                messagebox.showerror('修改文件名', '找不到输出图片，可能已被移动或删除。', parent=self.root)
                return
            except OSError:
                messagebox.showerror('修改文件名', '无法修改文件名，请检查图片是否被占用、名称长度和目录权限。', parent=self.root)
                return
            self.output_files[row] = target
            self.rows.set(row, 'output', target.name)
            self.details.set(f'已修改文件名：{target.name}')
            return

    def on_result_double_click(self, event):
        # 单击用于选中结果，双击输出文件名才打开图片。
        if self.rows.identify_region(event.x, event.y) == 'cell' and self.rows.identify_column(event.x) == '#2':
            self.open_result_file(self.rows.identify_row(event.y))

    def open_result_file(self, row):
        if path := self.output_files.get(row):
            try:
                os.startfile(path)
            except FileNotFoundError:
                messagebox.showerror('打开输出文件', '图片已移动或删除，找不到输出文件。', parent=self.root)
            except OSError:
                messagebox.showerror('打开输出文件', '无法打开图片，请检查系统的默认图片查看器。', parent=self.root)

    def copy_ocr(self, row):
        if not self.show_responses.get():
            return
        if text := self.ocr_texts.get(row):
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.details.set(f'已复制 {self.rows.set(row, "original")} 的接口响应')

    def edit_accounts(self):
        dialog = AccountDialog(self.root, self.presets, self.additional_accounts)
        self.root.wait_window(dialog)
        if dialog.saved is not None:
            self.additional_accounts = dialog.saved
            self.details.set(f'已保存 {len(dialog.saved)} 个新增 OCR 账号。')
            self.sync_buttons()

    def start(self):
        use_local = self.use_local_ocr.get()
        if not self.presets and not use_local:
            return
        if use_local:
            try:
                load_backend()
            except LocalOCRError as exc:
                messagebox.showerror('本地 OCR', str(exc), parent=self.root)
                return
        resume = self.latest_output is not None and len(self.results) < len(self.images)
        if not resume:
            self.reset_results()
        output = self.output.get()
        destination = (Path(output) if output else self.latest_output if resume else
                       desktop() / f'单据重命名-{datetime.now():%Y%m%d-%H%M%S}')
        self.latest_output = destination
        control = self.control = BatchControl()
        pending = [path for path in self.images if path not in self.results]
        start_index = len(self.results)
        accounts = self.presets + self.additional_accounts
        save_responses = self.show_responses.get()
        self.active_account = '本地 OCR' if use_local else ''
        self.batch_started = monotonic()
        self.details.set('正在加载识别模型，请稍候…' if use_local else '开始识别…')
        self.sync_buttons()

        def notify(event, data):
            self.events.put((event, data))

        def work():
            try:
                if use_local:
                    # 并行路数随电脑的 CPU 核数和内存自适应。
                    workers = default_worker_count()
                    with ParallelLocalRecognizer(pending, control, save_responses=save_responses,
                                                 prioritize=True, workers=workers) as recognize:
                        reason = run_batch(pending, destination, control, recognize, notify,
                                           start_index=start_index, save_responses=save_responses)
                else:
                    recognize = Recognizer(accounts, control, lambda name: notify('account', name))
                    reason = run_batch(pending, destination, control, recognize, notify,
                                       start_index=start_index, save_responses=save_responses)
            except OSError:
                reason = '无法创建或写入输出目录，请检查目录权限。'
            except Exception:
                reason = '处理遇到异常，已保留处理结果。'
            notify('done', (reason, monotonic()))

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        while not self.events.empty():
            event, data = self.events.get_nowait()
            if event == 'account':
                self.active_account = data
                if not self.control.stopped.is_set():
                    self.details.set(f'当前 OCR 账号：{data}')
            elif event == 'current' and not self.control.stopped.is_set():
                self.details.set(f'正在识别：{data}' + (f'（{self.active_account}）' if self.active_account else ''))
            elif event == 'result':
                path, name, error, text = data
                row = self.images[path]
                self.results[path] = error
                if name:
                    # 保存此行实际的输出路径，续跑改了输出目录也能打开旧结果。
                    self.output_files[row] = self.latest_output / name
                if text:
                    self.ocr_texts[row] = text
                self.rows.item(row, values=(path.name, name, error or '已完成', ACTION_GAP.join(self.row_actions(row))))
                self.progress.configure(value=len(self.results))
            elif event == 'done':
                reason, finished = data
                if self.batch_started is not None:
                    if self.pause_started is not None:
                        self.pause_total += monotonic() - self.pause_started
                        self.pause_started = None
                    self.batch_elapsed += finished - self.batch_started
                    self.batch_started = None
                self.control = None
                count = sum(not error for error in self.results.values())
                self.details.set(f'已处理 {len(self.results)}/{len(self.images)} 张，成功 {count} 张。' + reason)
                self.sync_buttons()
        self.refresh_elapsed()
        self.refresh_estimate()
        self.root.after(60, self.poll)

    def refresh_estimate(self):
        # 总张数与预估耗时。本地单张串行约 20 秒（实测吞吐 4.95 秒/张 × 4 路反推），
        # 除以并行路数即得整批耗时；百度按接口实测约 1.2 秒/张串行。
        # 运行中按已完成的实际速度实时刷新剩余时间；结束后显示实测平均速率。
        total = len(self.images)
        if not total:
            self.estimate_text.set('')
            return
        done = len(self.results)
        if self.control is not None and self.batch_started is not None:
            if done:
                # 剔除暂停时长：暂停期间有效耗时冻结，剩余时间不跳。
                effective = self.batch_elapsed + monotonic() - self.batch_started - self.pause_total
                if self.pause_started is not None:
                    effective -= monotonic() - self.pause_started
                rate = effective / done
                remaining = max(0.0, (total - done) * rate)
                label = '已暂停' if self.pause_started is not None else '已处理'
                self.estimate_text.set(f'{label} {done}/{total}，剩余约 {remaining / 60:.0f} 分钟')
            else:
                self.estimate_text.set(f'共 {total} 张，识别中…')
            return
        if self.control is None and self.batch_elapsed:
            rate = self.batch_elapsed / max(1, done) if done else 0
            self.estimate_text.set(f'平均 {rate:.1f} 秒/张')
            return
        if self.use_local_ocr.get():
            workers = max(1, min(default_worker_count(), total))
            minutes = total * 20 / workers / 60
        else:
            minutes = total * 1.2 / 60
        if minutes < 1:
            self.estimate_text.set(f'预计不足 1 分钟（共 {total} 张）')
        else:
            mode = f'，本地并行 {max(1, min(default_worker_count(), total))} 路' if self.use_local_ocr.get() else ''
            self.estimate_text.set(f'预计约 {minutes:.0f} 分钟（共 {total} 张{mode}）')

    def refresh_elapsed(self):
        # 记录整批墙钟时间，停止后保留，继续未处理时累加。
        seconds = self.batch_elapsed
        if self.batch_started is not None:
            seconds += monotonic() - self.batch_started
        hours, rest = divmod(int(seconds), 3600)
        minutes, seconds = divmod(rest, 60)
        value = f'用时 {hours:02d}:{minutes:02d}:{seconds:02d}'
        if self.elapsed_text.get() != value:
            self.elapsed_text.set(value)

    def pause(self):
        if self.control.paused.is_set():
            self.control.paused.clear()
            if self.pause_started is not None:
                # 暂停时长不计入速率与剩余时间。
                self.pause_total += monotonic() - self.pause_started
                self.pause_started = None
            self.pause_button.configure(text='暂停')
            self.details.set('已继续')
        elif self.batch_started is not None and self.pause_started is None:
            self.control.paused.set()
            self.pause_started = monotonic()
            self.pause_button.configure(text='继续')
            self.details.set('将在正在识别的图片处理后暂停')

    def stop(self):
        self.control.stopped.set()
        self.stop_button.configure(state='disabled')
        self.pause_button.configure(state='disabled')
        self.details.set('正在停止，等待当前操作返回…')

    def open_output(self):
        try:
            os.startfile(self.latest_output)
        except OSError:
            messagebox.showerror('输出文件夹', '无法打开输出文件夹。')

    def close(self):
        if self.control:
            self.stop()
            return
        self.root.destroy()


if __name__ == '__main__':
    # 在创建 Tk 窗口之前加载 ONNX Runtime 的 DLL，模型仍在后台按需初始化。
    try:
        load_backend()
    except LocalOCRError as error:
        if sys.stderr is not None:
            print(error, file=sys.stderr)
    window = tk.Tk()
    App(window)
    window.mainloop()
