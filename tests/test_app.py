import unittest
from unittest.mock import patch

import tkinter as tk

from app import App


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()

    def tearDown(self):
        self.root.destroy()

    def test_estimate_shows_total_and_minutes_for_local_mode(self):
        with patch('app.load_accounts', return_value=()), patch('app.load_backend'):
            app = App(self.root)
        from pathlib import Path
        app.use_local_ocr.set(True)
        with patch('local_receipt.default_worker_count', return_value=4):
            app.add_images([Path(f'单据{number}.jpg') for number in range(24)])
            self.assertEqual(app.estimate_text.get(), '预计约 2 分钟（共 24 张，本地并行 4 路）')
        app.reset_results()

    def test_estimate_updates_live_during_run(self):
        from billmind import BatchControl
        from pathlib import Path
        with patch('app.load_accounts', return_value=()), patch('app.load_backend'):
            app = App(self.root)
        app.use_local_ocr.set(True)
        app.add_images([Path(f'单据{number}.jpg') for number in range(24)])
        app.control = BatchControl()
        app.batch_started = 100.0
        now = [140.0]
        with patch('app.monotonic', side_effect=lambda: now[0]):
            app.refresh_estimate()
            self.assertEqual(app.estimate_text.get(), '共 24 张，识别中…')
            for row in list(app.rows.get_children())[:6]:
                app.results[row] = ''
            app.refresh_estimate()
            # 40 秒完成 6 张 → 6.7 秒/张，剩余 18 张约 2 分钟
            self.assertEqual(app.estimate_text.get(), '已处理 6/24，剩余约 2 分钟')
            now[0] = 200.0
            for row in list(app.rows.get_children())[6:12]:
                app.results[row] = ''
            app.refresh_estimate()
            # 100 秒完成 12 张 → 8.3 秒/张，剩余 12 张约 2 分钟
            self.assertEqual(app.estimate_text.get(), '已处理 12/24，剩余约 2 分钟')

    def test_estimate_shows_measured_rate_after_batch(self):
        with patch('app.load_accounts', return_value=()), patch('app.load_backend'):
            app = App(self.root)
        from pathlib import Path
        app.add_images([Path(f'单据{number}.jpg') for number in range(10)])
        app.batch_elapsed = 50.0
        for row in app.rows.get_children():
            app.results[row] = ''
        app.refresh_estimate()
        self.assertEqual(app.estimate_text.get(), '平均 5.0 秒/张')


    def test_remaining_estimate_freezes_during_pause(self):
        from billmind import BatchControl
        from pathlib import Path
        with patch('app.load_accounts', return_value=()), patch('app.load_backend'):
            app = App(self.root)
        app.add_images([Path(f'单据{number}.jpg') for number in range(24)])
        app.control = BatchControl()
        app.batch_started = 100.0
        now = [140.0]
        with patch('app.monotonic', side_effect=lambda: now[0]):
            for row in list(app.rows.get_children())[:6]:
                app.results[row] = ''
            app.refresh_estimate()
            self.assertEqual(app.estimate_text.get(), '已处理 6/24，剩余约 2 分钟')
            app.pause()
            now[0] = 200.0
            app.refresh_estimate()
            self.assertEqual(app.estimate_text.get(), '已暂停 6/24，剩余约 2 分钟')
            app.pause()
            now[0] = 210.0
            for row in list(app.rows.get_children())[6:7]:
                app.results[row] = ''
            app.refresh_estimate()
            # 有效耗时 = 210 - 100 - 60（暂停） = 50 秒 / 7 张，剩余 17 张约 2 分钟
            self.assertEqual(app.estimate_text.get(), '已处理 7/24，剩余约 2 分钟')


if __name__ == '__main__':
    unittest.main()
