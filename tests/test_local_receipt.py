import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from billmind import BatchControl, run_batch
from local_ocr.engine import LocalOCR, OCRItem, OCRResult
from local_receipt import (
    LocalReceiptRecognizer, ParallelLocalRecognizer, accept_prioritized, customer_company,
    default_worker_count, total_amount, total_without_label,
)


class LocalReceiptTests(unittest.TestCase):
    def result(self, *rows):
        items = tuple(OCRItem(text, [(0, y), (100, y), (100, y + 20), (0, y + 20)], 0.9)
                      for text, y in rows)
        return OCRResult(items, 0)

    def amount(self, *rows):
        return total_amount(self.result(*rows))[0]

    def test_priority_requires_template_and_agreeing_totals(self):
        header = (('广州金荣利销售单', 10), ('客户：测试皮具', 40), ('开单日期：2023-09-02', 70))
        total = ('合计金额（大写）：负贰拾参元整', 200)
        self.assertTrue(accept_prioritized(self.result(*header, total, ('￥-23', 200))))
        self.assertFalse(accept_prioritized(self.result(*header, total, ('￥23', 200))))
        self.assertFalse(accept_prioritized(self.result(*header, total)))
        self.assertFalse(accept_prioritized(self.result(*header, ('合计金额（大写）：', 200))))
        self.assertFalse(accept_prioritized(self.result(*header[1:], total, ('￥-23', 200))))

    def test_batch_can_enable_priority_without_repeating_ocr_after_acceptance(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.jpg'
            path.write_bytes(b'image')
            recognizer = LocalReceiptRecognizer(save_responses=True, prioritize=True)
            recognizer.ocr = Mock()
            result = self.result(('广州金荣利销售单', 10), ('客户：测试皮具', 40), ('开单日期：2023-09-02', 70),
                                 ('合计金额（大写）：负贰拾参元整', 200), ('￥-23', 200))
            recognizer.ocr.recognize_prioritized.return_value = (result, True)
            self.assertEqual(recognizer(path).amount, '-23')
            self.assertEqual(recognizer.last_response['passes'][0]['purpose'], 'layout_fast')
            recognizer.ocr.recognize.assert_not_called()
            recognizer.ocr.recognize_prioritized.side_effect = RuntimeError('fast path failed')
            recognizer.ocr.recognize.return_value = result
            self.assertEqual(recognizer(path).amount, '-23')
            self.assertEqual(recognizer.last_response['layout_error'], 'fast path failed')

    def test_priority_fallback_decodes_all_boxes_with_the_original_order(self):
        ocr = LocalOCR()
        ocr._engine = Mock(use_text_det=True, use_angle_cls=False, min_height=30, width_height_ratio=8, text_score=.5)
        engine = ocr._engine
        engine.load_img.return_value = np.zeros((200, 300, 3), dtype=np.uint8)
        boxes = [np.array([(1, y), (12, y), (12, y + 4), (1, y + 4)]) for y in (22, 87, 136, 182)]
        engine.text_detector.return_value = (boxes, .25)
        engine.sorted_boxes.return_value = boxes
        engine.get_crop_img_list.return_value = [np.full((4, 12 + i, 3), box[0, 1])
                                                 for i, box in enumerate(boxes)]
        recognizer = engine.text_recognizer
        recognizer.rec_batch_num = 4
        recognizer.resize_norm_img.side_effect = lambda crop, _: crop[0, 0, :1]
        recognizer.session.side_effect = lambda batch: (batch,)
        recognizer.postprocess_op.side_effect = lambda batch: [(str(y[0]), .9) for y in batch]
        regions = ((0, 0, 1, .3), (0, .56, 1, .82))
        result, fast = ocr.recognize_prioritized(Path('test.jpg'), regions, lambda _: False)
        engine.text_detector.assert_called_once()
        self.assertFalse(fast)
        self.assertEqual(result.texts, ['22', '87', '136', '182'])
        self.assertEqual([call.args[0][:, 0].tolist() for call in recognizer.session.call_args_list],
                         [[22, 136], [87, 182]])
        self.assertEqual({call.args[1] for call in recognizer.resize_norm_img.call_args_list}, {15 / 4})
        engine.text_detector.reset_mock()
        recognizer.session.reset_mock()
        result, fast = ocr.recognize_prioritized(Path('test.jpg'), regions, lambda _: True)
        self.assertTrue(fast)
        self.assertEqual(result.texts, ['22', '136'])
        recognizer.session.assert_called_once()
        engine.text_detector.assert_called_once()

    def test_uppercase_requires_complete_match(self):
        self.assertEqual(self.amount(('合计金额（大写）：贰拾参元整', 80)), '23')
        self.assertEqual(self.amount(('合计金额（大写）：壹佰柴拾元整', 80)), '170')
        self.assertIsNone(self.amount(('合计金额（大写）：壹佰政拾元整', 80)))

    def test_numeric_amount_must_be_on_total_row(self):
        label = ('合计金额（大写）：壹佰政拾元整', 80)
        self.assertIsNone(self.amount(label, ('￥35', 20)))
        self.assertEqual(self.amount(label, ('￥170', 83)), '170')

    def test_uppercase_misreads_are_repaired_in_amount_context(self):
        self.assertEqual(self.amount(('合计金额（大写）：贰佰柴拾玖元整', 80), ('￥279', 80)), '279')
        amount, _, warning = total_amount(self.result(('合计金额（大写）：肆佰玖拾叁元警', 80), ('￥493', 80)))
        self.assertEqual((amount, warning), ('493', ''))
        amount, _, warning = total_amount(self.result(('合计金额（大写）：捌仟贰佰式拾捌元整', 80), ('￥8228', 80)))
        self.assertEqual((amount, warning), ('8228', ''))
        self.assertEqual(self.amount(('合计金额（大写）：叁仟伍佰陆拾架元整', 80)), '3567')
        self.assertEqual(self.amount(('合计金额（大写）：负荣佰零贰元整', 80), ('￥-702', 80)), '-702')
        self.assertEqual(self.amount(('合计金额（大写）：叁升摄佰元整', 80), ('￥3800', 80)), '3800')

    def test_conflicting_amounts_require_review(self):
        result = self.result(('合计金额（大写）：拾伍元整', 80), ('￥75', 80))
        amount, _, warning = total_amount(result)
        self.assertEqual((amount, warning), ('15', '大小写金额不一致（大写 15，小写 75），差异：十位'))

    def test_skewed_total_and_misread_label_use_currency_on_same_line(self):
        title = self.result(('广州金荣利销售单', 45)).items[0]
        label = OCRItem('计金额（大写）：捌仟贰佰式拾捌元整',
                        [(183, 1115), (1160, 1153), (1158, 1209), (181, 1171)], .84)
        small = OCRItem('￥8228', [(1849, 1183), (2013, 1190), (2010, 1242), (1847, 1235)], .75)
        detail = OCRItem('￥33', [(1850, 999), (2000, 999), (2000, 1050), (1850, 1050)], .95)
        self.assertEqual(total_amount(OCRResult((title, label, small, detail), 0))[0], '8228')
        self.assertEqual(total_amount(OCRResult((title, label, detail), 0))[0], '8228')

    def test_blurred_total_label_can_use_the_footer_and_currency_column(self):
        title = self.result(('广州金荣利销售单', 77)).items[0]
        footer = OCRItem('如对我行所售商品的质量', [(231, 1344), (2537, 1333), (2538, 1379), (231, 1389)], .9)
        small = OCRItem('￥21', [(1859, 1240), (1968, 1243), (1967, 1298), (1858, 1295)], .8)
        reference = OCRItem('7788', small.box, .9)
        self.assertEqual(total_without_label(OCRResult((title, footer, small), 0), (3123, 1786)), '21')
        self.assertIsNone(total_without_label(OCRResult((title, footer, reference), 0), (3123, 1786)))
        self.assertIsNone(total_without_label(OCRResult((title, small), 0), (3123, 1786)))

    def test_cropped_total_accepts_number_merged_after_uppercase(self):
        result = self.result(('合计金额（大写）：柴元整7', 30))
        self.assertIsNone(total_amount(result)[0])
        self.assertEqual(total_amount(result, total_crop=True)[0], '7')

    def test_stamped_total_conflict_resolves_via_red_suppressed_reread(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 300), 'red').save(path)
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            header, customer, upper = self.result(('广州金荣利销售单', 10), ('客户：测试皮具', 55),
                                                   ('合计金额（大写）：柴佰贰拾伍元整', 200)).items
            small = OCRItem('1785', [(240, 200), (270, 200), (270, 220), (240, 220)], .55)
            recognizer.ocr.recognize.side_effect = [
                OCRResult((header, customer, upper, small), 1),
            ]
            recognizer.ocr.decode_strip.side_effect = [
                self.result(('合计金额（大写）：柒佰贰拾伍元整', 0)),
                self.result(('合计金额（大写）：柒佰贰拾伍元整', 0)),
                self.result(('1785', 0)),
                self.result(('￥725', 0)),
            ]
            recognizer.ocr.recognize_red_channel_line.return_value = self.result(('￥785', 0))
            result = recognizer(path)
            self.assertEqual(result.amount, '725')
            self.assertIn('淡化红章后重读一致', result.amount_warning)
            self.assertTrue(recognizer.last_response['passes'][-1]['suppress_red'])

    def test_truncated_small_reread_cannot_block_confirmation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 200), 'white').save(path)
            recognizer = LocalReceiptRecognizer()
            recognizer.ocr = Mock()
            upper = self.result(('合计金额（大写）：拾伍元整', 80)).items[0]
            small = OCRItem('￥150', [(220, 80), (300, 80), (300, 100), (220, 100)], .8)
            recognizer.ocr.recognize.side_effect = [
                OCRResult((upper, small), 1),
            ]
            recognizer.ocr.decode_strip.side_effect = [
                self.result(('壹佰伍拾元整', 0)),
                self.result(('￥15', 0)),
            ]
            receipt = recognizer(path)
            self.assertEqual(receipt.amount, '150')
            self.assertEqual(receipt.amount_warning, '')

    def test_upscaled_crop_doubles_recognition_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (100, 60), 'white').save(path)
            ocr = LocalOCR()
            engine = Mock(return_value=([], {}))
            ocr._engine = engine
            ocr.recognize(path, (10, 10, 50, 40), upscale=True)
            self.assertEqual(engine.call_args[0][0].shape[:2], (60, 80))
            ocr.recognize(path, (10, 10, 50, 40))
            self.assertEqual(engine.call_args[0][0].shape[:2], (30, 40))

    def test_handwritten_total_below_the_label_row_beats_table_sums(self):
        # 金荣利模板：合计行上印着表格的数量/金额小计，手写 ￥ 合计在下方一格。
        title = self.result(('广州金荣利销售单', 45)).items[0]
        label = OCRItem('合计金额（大写）：肆佰伍拾元整',
                        [(235, 1222), (1069, 1268), (1066, 1327), (232, 1281)], .83)
        qty_sum = OCRItem('200', [(1575, 1214), (1663, 1221), (1660, 1270), (1571, 1263)], .75)
        amount_sum = OCRItem('200', [(2016, 1241), (2107, 1245), (2104, 1297), (2014, 1293)], .75)
        small = OCRItem('￥450', [(1923, 1323), (2062, 1334), (2058, 1390), (1919, 1379)], .69)
        amount, _, warning = total_amount(OCRResult((title, label, qty_sum, amount_sum, small), 0))
        self.assertEqual((amount, warning), ('450', ''))
        # 下方一格以外的 ￥ 不收，避免把备注区的数字当合计。
        far = OCRItem('￥60', [(1923, 1523), (2062, 1534), (2058, 1590), (1919, 1579)], .69)
        amount, _, _ = total_amount(OCRResult((title, label, qty_sum, amount_sum, far), 0))
        self.assertEqual(amount, '450')

    def test_compressed_customer_line_is_reread_without_squeeze(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (1200, 300), 'white').save(path)
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            wide = OCRItem('客户：亿想电话：18888782688',
                           [(183, 397), (986, 397), (986, 453), (183, 453)], .92)
            recognizer.ocr.recognize.return_value = OCRResult((wide,), 1)
            recognizer.ocr.decode_strip.return_value = self.result(('客户：亿恩电话：1888', 0))
            receipt = recognizer(path)
            self.assertEqual(receipt.customer, '亿恩')
            self.assertEqual(recognizer.last_response['passes'][-1]['purpose'], 'customer_name')
            # 条带截短了名字时拒绝采纳，保留整图读法。
            recognizer.ocr.decode_strip.return_value = self.result(('客户：亿电', 0))
            receipt = recognizer(path)
            self.assertEqual(receipt.customer, '亿想')
            # 行没有压缩（宽高比不超过 8）时不再重读。
            narrow = OCRItem('客户：巴迪电话：15024205655',
                             [(208, 45), (564, 45), (564, 96), (208, 96)], .9)
            recognizer.ocr.recognize.return_value = OCRResult((narrow,), 1)
            recognizer.ocr.decode_strip.return_value = self.result(('客户：巴恩电话：150', 0))
            recognizer.ocr.decode_strip.reset_mock()
            receipt = recognizer(path)
            self.assertEqual(receipt.customer, '巴迪')
            recognizer.ocr.decode_strip.assert_not_called()

    def test_default_worker_count_follows_cpu_and_memory(self):
        with patch('local_receipt.installed_memory_gb', return_value=16.0), \
                patch('local_receipt.os.cpu_count', return_value=8):
            self.assertEqual(default_worker_count(), 4)
        with patch('local_receipt.installed_memory_gb', return_value=32.0), \
                patch('local_receipt.os.cpu_count', return_value=16):
            self.assertEqual(default_worker_count(), 8)
        with patch('local_receipt.installed_memory_gb', return_value=8.0), \
                patch('local_receipt.os.cpu_count', return_value=16):
            self.assertEqual(default_worker_count(), 2)
        with patch('local_receipt.installed_memory_gb', return_value=0.0), \
                patch('local_receipt.os.cpu_count', return_value=4):
            self.assertEqual(default_worker_count(), 2)

    def test_customer_strip_cut_weights_digit_width_and_rejects_truncation(self):
        # 数字比汉字窄：切口按像素宽度加权，否则会切掉名字最后一个字。
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (1200, 500), 'white').save(path)
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            wide = OCRItem('客户：潮帮何志球电话：18307669638',
                           [(180, 358), (1154, 362), (1154, 421), (180, 417)], .91)
            recognizer.ocr.recognize.return_value = OCRResult((wide,), 1)
            # 重读带读出「潮帮 何志」——去空格后比整图短一字，必须拒绝。
            recognizer.ocr.decode_strip.return_value = self.result(('客户：潮帮 何志', 0))
            receipt = recognizer(path)
            self.assertEqual(receipt.customer, '潮帮何志球')
            cut = recognizer.ocr.decode_strip.call_args[0][1]
            # 名字「球」结束于约 46% 行宽，切口必须越过它（旧按字符数算只到 41%）。
            self.assertGreater(cut[2] - wide.box[0][0], (wide.box[1][0] - wide.box[0][0]) * .46)

    def test_negative_total_ignores_negative_detail(self):
        self.assertEqual(self.amount(('-832.5', 10), ('合计金额（大写）：负捌佰参拾参元整-833！', 80)), '-833')
        self.assertEqual(self.amount(('合计金额（大写）：负捌佰参拾参元整-833一！', 80)), '-833')
        self.assertEqual(self.amount(('合计金额（大写）：负捌佰参拾参元整', 80), ('￥−833', 80)), '-833')
        self.assertEqual(self.amount(('合计金额（大写）：负贰拾参元整', 80)), '-23')
        self.assertIsNone(self.amount(('合计金额（大写）：负捌佰参拾叁参元整', 80)))
        self.assertIsNone(self.amount(('合计金额（大写）：叁拾壹佰元整', 80)))

    def test_currency_embedded_in_total_row_and_incomplete_uppercase(self):
        result = self.result(('合计金额（大写）：壹仟架佰壹拾陆元整￥1716之衣光！', 80))
        amount, _, warning = total_amount(result)
        self.assertEqual((amount, warning), ('1716', ''))
        self.assertIsNone(self.amount(('合计金额（大写）：壹仟佰壹拾陆元整', 80)))

    def test_batch_marks_conflict_in_filename_and_status(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (200, 200)).save(path)
            recognizer = LocalReceiptRecognizer()
            recognizer.ocr = Mock()
            recognizer.ocr.recognize.return_value = self.result(
                ('日期：2023-09-02', 0), ('客户：巴迪', 35),
                ('合计金额（大写）：拾伍元整', 80), ('￥75', 80),
            )
            recognizer.ocr.decode_strip.return_value = recognizer.ocr.recognize.return_value
            events = []
            run_batch([path], Path(tmp) / 'out', BatchControl(), recognizer,
                      lambda event, data: events.append(data) if event == 'result' else None)
            _, name, status, _ = events[0]
            self.assertEqual(name, '2023-09-02巴迪￥15（金额待核对）.png')
            self.assertEqual(status, '需核对：大小写金额不一致（大写 15，小写 75），差异：十位')

    def test_complete_uppercase_survives_unreadable_reread(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 200), 'white').save(path)
            recognizer = LocalReceiptRecognizer()
            recognizer.ocr = Mock()
            upper = self.result(('合计金额大写）：壹万玖仟捌佰参拾贰元整', 80)).items[0]
            small = OCRItem('￥19882', [(220, 80), (300, 80), (300, 100), (220, 100)], 0.8)
            recognizer.ocr.recognize.side_effect = [
                OCRResult((upper, small), 1),
            ]
            recognizer.ocr.decode_strip.side_effect = [
                self.result(('合计金额（大写）：登万玖仟拥佰参拾赋元整', 0)),
                self.result(('￥198', 0)),
            ]
            receipt = recognizer(path)
            self.assertEqual(receipt.amount, '19832')
            self.assertIn('大写 19832，小写 19882', receipt.amount_warning)

    def test_reread_uppercase_can_confirm_original_small_amount(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 200), 'white').save(path)
            recognizer = LocalReceiptRecognizer()
            recognizer.ocr = Mock()
            upper = self.result(('合计金额（大写）：拾肆元整', 80)).items[0]
            small = OCRItem('￥74', [(220, 80), (300, 80), (300, 100), (220, 100)], .8)
            recognizer.ocr.recognize.side_effect = [
                OCRResult((upper, small), 1),
            ]
            recognizer.ocr.decode_strip.side_effect = [
                self.result(('柒拾肆元整', 0)), self.result(('2天', 0)),
            ]
            receipt = recognizer(path)
            self.assertEqual(receipt.amount, '74')
            self.assertEqual(receipt.amount_warning, '')

    def test_incomplete_uppercase_is_confirmed_only_by_matching_reread(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 200)).save(path)
            full = self.result(('客户：皇勤', 35), ('合计金额（大写）：壹仟佰元整', 80), ('￥1800', 80))
            for text, warning in (('壹仟捌佰元整', ''), ('壹仟柒佰元整', '大写 1700，小写 1800'),
                                  ('壹仟佰元整', '大写缺字')):
                with self.subTest(text=text):
                    recognizer = LocalReceiptRecognizer(save_responses=True)
                    recognizer.ocr = Mock()
                    recognizer.ocr.recognize.side_effect = [full]
                    recognizer.ocr.decode_strip.side_effect = [self.result(('合计金额（大写）', 0), (text, 25))]
                    receipt = recognizer(path)
                    self.assertEqual(receipt.amount, '1800')
                    if warning:
                        self.assertIn(warning, receipt.amount_warning)
                    else:
                        self.assertEqual(receipt.amount_warning, '')
                    self.assertEqual(recognizer.last_response['passes'][-1]['purpose'], 'uppercase_total')

    def test_customer_phone_overlap_requires_recheck_and_preserves_real_suffix(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 200)).save(path)
            customer = self.result(('客户：巴迪电', 35)).items[0]
            for phone_left, retry_text, expected in ((95, '巴迪', '巴迪'), (95, '客户：巴迪电', '巴迪电'),
                                                       (101, None, '巴迪电')):
                with self.subTest(phone_left=phone_left, retry_text=retry_text):
                    phone = OCRItem('电话：15024205655', [(phone_left, 35), (200, 35), (200, 55), (phone_left, 55)], .8)
                    recognizer = LocalReceiptRecognizer(save_responses=True)
                    recognizer.ocr = Mock()
                    recognizer.ocr.recognize.side_effect = [OCRResult((customer, phone), 0)]
                    if retry_text:
                        recognizer.ocr.decode_strip.side_effect = [self.result((retry_text, 0))]
                    self.assertEqual(recognizer(path).customer, expected)
                    self.assertEqual(recognizer.ocr.recognize.call_count, 1)

    def test_red_suppressed_reread_can_confirm_conflict(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (400, 200), 'red').save(path)
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            upper = self.result(('合计金额（大写）：拾伍元整', 80)).items[0]
            small = OCRItem('￥75', [(220, 80), (300, 80), (300, 100), (220, 100)], 0.8)
            recognizer.ocr.recognize.side_effect = [
                OCRResult((upper, small), 1),
            ]
            recognizer.ocr.decode_strip.side_effect = [
                self.result(('拾伍元整', 0),), self.result(('￥75', 0)),
                self.result(('￥15', 0)),
            ]
            receipt = recognizer(path)
            self.assertEqual(receipt.amount, '15')
            self.assertIn('淡化红章后重读一致', receipt.amount_warning)
            self.assertTrue(recognizer.last_response['passes'][-1]['suppress_red'])

    def test_fill_only_missing_places_without_overwriting_known_digits(self):
        result = self.result(('合计金额（大写）：壹万玖仟捌佰□拾贰元整', 80), ('￥19889', 80))
        amount, _, warning = total_amount(result)
        self.assertEqual(amount, '19882')
        self.assertIn('大写缺字，已按小写补位', warning)
        self.assertIn('个位', warning)
        self.assertEqual(self.amount(('合计金额（大写）：壹万零叁拾贰元整', 80), ('￥19882', 80)), '10032')
        self.assertEqual(self.amount(('合计金额（大写）：壹万玖□捌佰参拾贰元整', 80), ('￥19882', 80)), '19882')
        self.assertEqual(self.amount(('合计金额（大写）：负壹佰□拾贰元整', 80), ('￥-189', 80)), '-182')

    def test_debug_records_full_image_retry_and_final_amount(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (200, 200)).save(path)
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            recognizer.ocr.recognize.side_effect = [
                self.result(('合计金额（大写）：壹佰政拾元整', 80)),
                RuntimeError('本地识别失败'),
            ]
            recognizer.ocr.decode_strip.side_effect = [
                self.result(('合计金额：￥170', 5)),
            ]
            self.assertEqual(recognizer(path).amount, '170')
            record = recognizer.last_response
            full, retry = record['passes']
            self.assertIsNone(full['crop'])
            self.assertEqual(full['items'][0]['text'], '合计金额（大写）：壹佰政拾元整')
            self.assertEqual(retry['crop'], (0, 75, 200, 106))
            self.assertEqual(retry['items'][0]['score'], 0.9)
            self.assertEqual(record['receipt']['amount'], '170')
            with self.assertRaises(RuntimeError):
                recognizer(path)
            self.assertEqual(recognizer.last_response['passes'], [])
            self.assertEqual(recognizer.last_response['error'], '本地识别失败')

    def test_customer_company_handles_missing_colon_and_misread_label(self):
        for text in ('客户广州市测试皮具有限公司刘先生电话：123',
                     '窖户：广州市测试皮具有限公司 刘先生',
                     '户：广州市测试皮具有限公司黄生电话：123',
                     '1客户，广州市测试皮具有限公司 黄生'):
            self.assertEqual(customer_company(self.result((text, 10))), '广州市测试皮具有限公司')
        self.assertEqual(customer_company(self.result(('客户签字：', 10), ('广州金荣利销售单', 40))), '')

    def test_customer_retry_band_uses_generic_label_extraction(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (1000, 1000)).save(path)
            recognizer = LocalReceiptRecognizer()
            recognizer.ocr = Mock()
            recognizer.ocr.recognize.side_effect = [
                self.result(('广州金荣利销售单', 0), ('合计金额：￥19832', 80)),
                self.result(('客户：莉宝皮具电话：13829719', 10)),
            ]
            receipt = recognizer(path)
            self.assertEqual(receipt.customer, '莉宝皮具')
            self.assertIn('客户名补识别，请核对', receipt.customer_warning)

    def test_exact_duplicate_reuses_only_ocr_result(self):
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / '第一张.jpg'
            second = Path(tmp) / '副本.jpg'
            first.write_bytes(b'image contents')
            second.write_bytes(first.read_bytes())
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            recognizer.ocr.recognize.return_value = self.result(
                ('客户：测试皮具', 35), ('合计金额：￥19832', 80),
            )
            self.assertEqual(recognizer(first), recognizer(second))
            self.assertTrue(recognizer.last_response['cache_hit'])
            recognizer.ocr.recognize.assert_called_once()
            second.write_bytes(b'changed image contents')
            recognizer(second)
            self.assertNotIn('cache_hit', recognizer.last_response)
            self.assertEqual(recognizer.ocr.recognize.call_count, 2)

    def test_parallel_batch_keeps_order_and_reuses_duplicate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / f'{i}.jpg' for i in range(3)]
            for path, content in zip(files, (b'a', b'b', b'a')):
                path.write_bytes(content)
            control = BatchControl()
            engine = Mock()
            engine.return_value.recognize.return_value = self.result(('合计金额：￥23', 80))
            events = []
            with patch('local_receipt.LocalOCR', engine):
                with ParallelLocalRecognizer(files, control, save_responses=True) as recognize:
                    run_batch(files, root / 'out', control, recognize,
                              lambda event, data: events.append(data) if event == 'result' else None,
                              save_responses=True)
            self.assertEqual([result[0] for result in events], files)
            self.assertEqual(engine.return_value.recognize.call_count, 2)
            self.assertIn('"cache_hit": true', events[-1][3])

    def test_parallel_recognizer_falls_back_to_serial_after_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / f'{i}.jpg' for i in range(2)]
            for i, path in enumerate(files):
                path.write_bytes(bytes([i]))
            with ParallelLocalRecognizer(files, BatchControl()) as recognize:
                recognize.read = Mock(side_effect=RuntimeError('parallel failed'))
                recognize.fallback.ocr = Mock()
                recognize.fallback.ocr.recognize.return_value = self.result(('合计金额：￥23', 80))
                self.assertEqual(recognize(files[0]).amount, '23')
                self.assertIsNone(recognize.pool)
                self.assertEqual(recognize(files[1]).amount, '23')
                self.assertEqual(recognize.fallback.ocr.recognize.call_count, 2)

    def test_missing_customer_retries_known_header_and_flags_review(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / '单据.png'
            Image.new('RGB', (1000, 1000)).save(path)
            recognizer = LocalReceiptRecognizer(save_responses=True)
            recognizer.ocr = Mock()
            recognizer.ocr.recognize.side_effect = [
                self.result(('广州金荣利销售单', 0), ('合计金额：￥19832', 80)),
                self.result(('客户广州市测试皮具有限公司刘先生电话：123', 10)),
            ]
            events = []
            run_batch([path], Path(tmp) / 'out', BatchControl(), recognizer,
                      lambda event, data: events.append(data) if event == 'result' else None)
            self.assertIn('广州市测试皮具有限公司￥19832', events[0][1])
            self.assertIn('客户名补识别，请核对', events[0][2])
            self.assertEqual(recognizer.last_response['passes'][-1]['purpose'], 'customer')
