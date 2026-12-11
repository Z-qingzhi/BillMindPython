import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from account_store import load_additional_accounts, save_additional_accounts
from billmind import BatchControl, Receipt, extract_receipt, run_batch
from ocr import Account, Recognizer, TemporaryError, image_body, load_accounts


LINES = ['客户名称：示例皮具张R', '日期：2026-10-0309：41', '合计金额（大写）：贰拾元整', '￥20']


class ReceiptTests(unittest.TestCase):
    def test_extraction(self):
        self.assertEqual(extract_receipt(LINES), Receipt('示例皮具', '2026-10-03', '20'))
        self.assertEqual(extract_receipt(['客户名称', '示例门市', '开单日期：2026年9月8日', '合计金额（大写）：壹仟捌佰柒拾叁元伍角']),
                         Receipt('示例门市', '2026-09-08', '1873.5'))
        self.assertEqual(extract_receipt(['客户名：示例', '日期：2026-02-30', '合计：12件']), Receipt('示例'))
        self.assertEqual(extract_receipt(['总计：000.00']).amount, '0')

    def test_ocr_date_prefix_is_used_only_for_labeled_dates(self):
        self.assertEqual(extract_receipt(['开单日期：2023:09-0518230:38']).date, '2023-09-05')
        self.assertEqual(extract_receipt(['开单日期：２０２３－０９：０５18:30:38']).date, '2023-09-05')
        self.assertEqual(extract_receipt(['开单日期：2023:02-3018230:38']).date, '')
        self.assertEqual(extract_receipt(['开单单号：ASD202309050051', '备注：2023:09-0518230:38']).date, '')

    def test_customer_label_tolerates_noise_and_misreads(self):
        self.assertEqual(extract_receipt(['1客户：莉宝皮具', '电话：13829757199']).customer, '莉宝皮具')
        self.assertEqual(extract_receipt(['1客户：得亿钟小姐电话：15011758810']).customer, '得亿钟小姐')
        self.assertEqual(extract_receipt(['1客户：DH-骏茂皮革朱先生电话：8691228886912288']).customer, 'DH-骏茂皮革')
        self.assertEqual(extract_receipt(['客户，广州市霖晟皮具有限公司 黄生 电话：13622883796']).customer,
                         '广州市霖晟皮具有限公司')
        self.assertEqual(extract_receipt(['户：广州市霖晟皮具有限公司黄生电话：13622883796']).customer,
                         '广州市霖晟皮具有限公司')
        for line in ('账户：测试', '客户签字：', '1客户签字：测试'):
            self.assertEqual(extract_receipt([line, '广州金荣利销售单']).customer, '')

    def test_real_receipt_templates(self):
        self.assertEqual(extract_receipt(['客户：宏达加工厂 成峰皮具 电话：13392464446', '开单日期：2023-09-14 14:46:04',
                                          '合计金额（大写）：贰万陆仟玖佰贰拾肆元整', '￥26924']),
                         Receipt('宏达加工厂 成峰皮具', '2023-09-14', '26924'))
        self.assertEqual(extract_receipt(['客户名称：晟来馨皮具 13288475369 王先生', '日期：2026-10-03 14:31',
                                          '合计金额（大写）：伍仟贰佰柒拾肆元整', '￥5274']),
                         Receipt('晟来馨皮具', '2026-10-03', '5274'))
        self.assertEqual(extract_receipt(['客户名称：亿好 阿英 13928715333', '日期：2026-11-03 11:28']),
                         Receipt('亿好 阿英', '2026-11-03'))
        self.assertEqual(extract_receipt(['客户：广州市霖晟皮具有限公司黄生电话：13622883796',
                                          '开单日期：2023-09-04']),
                         Receipt('广州市霖晟皮具有限公司', '2023-09-04'))

    def test_amount_rules(self):
        self.assertEqual(extract_receipt(['￥231', '合计：￥23']).amount, '23')
        self.assertEqual(extract_receipt(['合计金额（大写）：贰拾参元整']).amount, '23')
        self.assertEqual(extract_receipt(['合计金额（大写）：壹仟捌佰柒拾叁元伍角']).amount, '1873.5')
        self.assertEqual(extract_receipt(['合计金额（大写）：贰拾元整', '￥20']).amount, '20')
        self.assertIsNone(extract_receipt(['客户名称：亿好 阿英', '日期：2026-11-03']).amount)

    def test_copy_150_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / '输出'
            output.mkdir()
            existing = output / '2026-10-03示例皮具￥20.jpg'
            existing.write_bytes(b'existing')
            sources = [root / f'单据{number}.jpg' for number in range(150)]
            for source in sources:
                source.write_bytes(source.stem.encode('utf-8'))
            results = []
            reason = run_batch(sources, output, BatchControl(), lambda source: [] if source == sources[100] else LINES,
                               lambda event, data: results.append(data) if event == 'result' else None)
            self.assertEqual(reason, '')
            self.assertEqual(len(list(output.glob('*.jpg'))), 151)
            self.assertEqual(results[100][1], '未找到日期(100)未找到客户(100)未找到金额（带￥符号）(100).jpg')
            self.assertEqual(results[-1][1], '2026-10-03示例皮具￥20 150.jpg')
            self.assertEqual((output / results[-1][1]).read_bytes(), sources[-1].read_bytes())
            self.assertEqual(existing.read_bytes(), b'existing')

    def test_missing_fields_keep_recognized_parts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / '输出'
            cases = [
                (LINES[:2], '2026-10-03示例皮具未找到金额（带￥符号）(0).jpg', '需核对：金额'),
                ([LINES[0]], '未找到日期(1)示例皮具未找到金额（带￥符号）(1).jpg', '需核对：日期、金额'),
                ([LINES[1], '￥0'], '2026-10-03未找到客户(2)￥0.jpg', '需核对：客户名'),
                ([*LINES[:2], '￥0'], '2026-10-03示例皮具￥0.jpg', ''),
                (None, '重命名失败-单据4.jpg', 'OCR 返回异常'),
            ]
            sources = [root / f'单据{index}.jpg' for index in range(len(cases))]
            for source in sources:
                source.write_bytes(b'original')
            inputs = dict(zip(sources, (case[0] for case in cases)))
            results = []

            def recognize(source):
                if inputs[source] is None:
                    raise ValueError('OCR 返回异常')
                return inputs[source]

            run_batch(sources, output, BatchControl(), recognize,
                      lambda event, data: results.append(data[1:3]) if event == 'result' else None)
            self.assertEqual(results, [case[1:] for case in cases])
            run_batch(sources[:1], output, BatchControl(), recognize,
                      lambda event, data: results.append(data[1:3]) if event == 'result' else None, start_index=4)
            self.assertEqual(results[-1], ('2026-10-03示例皮具未找到金额（带￥符号）(4).jpg', '需核对：金额'))

    def test_ocr_response_is_returned_and_saved_without_normalizing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / '单据.jpg'
            Image.new('RGB', (40, 40)).save(source, format='JPEG')
            output = root / '输出'
            lines = ['客户名称：示例  ', '日期：２０２６-１０-０３']
            responses = [
                {'log_id': 123, 'words_result_num': 2, 'words_result': [{'words': line} for line in lines]},
                {'log_id': 456, 'error_code': 216201, 'error_msg': 'image format error'},
            ]
            replies = iter([responses[0], *responses])

            def send(target, _body):
                if not urlsplit(target).query:
                    return {'access_token': 'mock-token', 'expires_in': 3600}
                return next(replies)

            control = BatchControl()
            recognize = Recognizer([Account('测试', 'mock', 'mock')], control, lambda _: None, send=send, interval=0)
            results = []
            notify = lambda event, data: results.append(data) if event == 'result' else None
            self.assertEqual(run_batch([source], root / '默认输出', control, recognize, notify), '')
            self.assertEqual(results.pop()[3], '')
            self.assertFalse((root / '默认输出' / 'OCR接口响应.txt').exists())
            for index in range(2):
                self.assertEqual(run_batch([source], output, control, recognize, notify,
                                           start_index=index, save_responses=True), '')
            report = (output / 'OCR接口响应.txt').read_text(encoding='utf-8')
            self.assertEqual([json.loads(result[3]) for result in results], responses)
            self.assertTrue(all(result[3] in report for result in results))
            self.assertNotIn('mock-token', report)
            self.assertTrue(all(result[1] in report for result in results))
            self.assertEqual(results[1][1], '重命名失败-单据.jpg')

    def test_stopped_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / '单据.jpg'
            source.write_bytes(b'original')
            output = root / '输出'
            control = BatchControl()

            control.paused.set()
            control.stopped.set()
            self.assertEqual(run_batch([source], output, control, lambda _: LINES, lambda *_: None), '已停止')
            self.assertEqual(list(output.iterdir()), [])
            self.assertEqual(run_batch([source], output, BatchControl(), lambda _: LINES, lambda *_: None), '')
            self.assertEqual(len(list(output.glob('*.jpg'))), 1)

    def test_ocr_account_switch_and_image_conversion(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / '单据.webp'
            Image.new('RGBA', (40, 40), 'white').save(path)
            used = []
            calls = []

            def send(target, body):
                request = urlsplit(target)
                fields = parse_qs(body.decode('ascii'))
                if request.path.endswith('/token'):
                    return {'access_token': fields['client_id'][0], 'expires_in': 3600}
                self.assertTrue(base64.b64decode(fields['image'][0]).startswith(b'\xff\xd8'))
                token = parse_qs(request.query)['access_token'][0]
                calls.append(token)
                return {'error_code': 17} if token != 'test-4' else {'words_result': [{'words': line} for line in LINES]}

            accounts = [Account(f'账号 {number}', f'test-{number}', 'mock') for number in range(1, 5)]
            recognize = Recognizer(accounts, BatchControl(), used.append, send=send, interval=0)
            self.assertEqual(recognize(path), LINES)
            self.assertEqual(recognize(path), LINES)
            self.assertEqual(used, [account.name for account in accounts])
            self.assertEqual(calls, ['test-1', 'test-2', 'test-3', 'test-4', 'test-4'])

    def test_original_png_submission(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / '原图.png'
            Image.new('RGB', (40, 40), 'white').save(path)
            fields = parse_qs(image_body(path).decode('ascii'))
            self.assertEqual(base64.b64decode(fields['image'][0]), path.read_bytes())

    def test_fixed_account_order_and_duplicate_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / 'ocr-accounts.json'
            rows = [{'name': f'账号 {number}', 'apiKey': f'mock-{number}', 'secretKey': 'mock'} for number in (3, 1, 2)]
            config.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
            self.assertEqual([account.name for account in load_accounts(config)], [row['name'] for row in rows])
            config.write_text(json.dumps(rows + [rows[0]]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_accounts(config)

    def test_quota_switch_retries_same_image_and_continues_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = [root / f'单据{number}.png' for number in range(3)]
            for number, source in enumerate(sources):
                Image.new('RGB', (40, 40), (number, 0, 0)).save(source)
            images = [source.read_bytes() for source in sources]
            calls = []

            def send(target, body):
                query = urlsplit(target).query
                fields = parse_qs(body.decode('ascii'))
                if not query:
                    return {'access_token': fields['client_id'][0], 'expires_in': 3600}
                token = parse_qs(query)['access_token'][0]
                index = images.index(base64.b64decode(fields['image'][0]))
                calls.append((token, index))
                if index == 1 and token in {'mock-1', 'mock-2'}:
                    return {'error_code': 17 if token == 'mock-1' else 19}
                return {'words_result': [{'words': line} for line in LINES]}

            control = BatchControl()
            accounts = [Account(f'账号 {number}', f'mock-{number}', 'mock') for number in range(1, 4)]
            recognizer = Recognizer(accounts, control, lambda _name: None, send=send, interval=0)
            results = []
            reason = run_batch(sources, root / '输出', control, recognizer,
                               lambda event, value: results.append(value) if event == 'result' else None)
            self.assertEqual(reason, '')
            self.assertEqual([result[2] for result in results], ['', '', ''])
            self.assertEqual(calls, [('mock-1', 0), ('mock-1', 1), ('mock-2', 1), ('mock-3', 1), ('mock-3', 2)])

    def test_quota_and_request_errors_do_not_abort_batch(self):
        scenarios = [
            ('所有账号无额度', [17, 19], ['mock-1', 'mock-2'], ['重命名失败-单据0.png', '重命名失败-单据1.png'], '没有可用的 OCR 账号'),
            ('限流后换号', [18, 18, 18, 0, 0], ['mock-1'] * 3 + ['mock-2'] * 2,
             ['2026-10-03示例皮具￥20.png', '2026-10-03示例皮具￥20 2.png'], ''),
            ('限流账号下一张恢复', [18, 18, 18, 19, 0], ['mock-1'] * 3 + ['mock-2', 'mock-1'],
             ['重命名失败-单据0.png', '2026-10-03示例皮具￥20.png'], '限流'),
            ('网络错误后下一张恢复', [None, None, None, 0], ['mock-1'] * 4,
             ['重命名失败-单据0.png', '2026-10-03示例皮具￥20.png'], '连接失败'),
            ('单张请求报错', [216201, 0], ['mock-1'] * 2,
             ['重命名失败-单据0.png', '2026-10-03示例皮具￥20.png'], '216201'),
        ]
        accounts = [Account(f'账号 {number}', f'mock-{number}', 'mock') for number in (1, 2)]
        for title, responses, expected_calls, expected_names, first_error in scenarios:
            with self.subTest(title=title), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                sources = [root / f'单据{number}.png' for number in range(2)]
                for source in sources:
                    Image.new('RGB', (40, 40)).save(source)
                calls = []
                codes = iter(responses)

                def send(target, body):
                    query = urlsplit(target).query
                    if not query:
                        return {'access_token': parse_qs(body.decode('ascii'))['client_id'][0], 'expires_in': 3600}
                    calls.append(parse_qs(query)['access_token'][0])
                    code = next(codes)
                    if code is None:
                        raise TemporaryError('连接失败')
                    return {'error_code': code} if code else {'words_result': [{'words': line} for line in LINES]}

                control = BatchControl()
                recognizer = Recognizer(accounts, control, lambda _: None, send=send, interval=0)
                results = []
                with patch.object(control, 'delay'):
                    reason = run_batch(sources, root / '输出', control, recognizer,
                                       lambda event, value: results.append(value) if event == 'result' else None)
                self.assertEqual(reason, '')
                self.assertEqual(calls, expected_calls)
                self.assertEqual([result[1] for result in results], expected_names)
                if first_error:
                    self.assertIn(first_error, results[0][2])
                else:
                    self.assertEqual(results[0][2], '')
                for source, filename, _, _ in results:
                    self.assertEqual((root / '输出' / filename).read_bytes(), source.read_bytes())

    def test_additional_accounts_stay_separate_encrypted_and_ordered(self):
        presets = tuple(Account(f'预置 {number}', f'fixed-{number}', 'mock') for number in range(1, 4))
        additional = (Account('新增甲', 'added-first', 'mock-secret-one'), Account('新增乙', 'added-second', 'mock-secret-two'))
        with tempfile.TemporaryDirectory() as temporary, patch('account_store.SETTINGS', Path(temporary) / 'accounts.bin') as config:
            self.assertEqual(load_additional_accounts(presets), ())
            with self.assertRaisesRegex(ValueError, '不能与预置账号重复'):
                save_additional_accounts(presets, [Account('重复', 'fixed-2', 'mock')])
            self.assertFalse(config.exists())
            save_additional_accounts(presets, additional)
            self.assertNotIn(b'mock-secret-one', config.read_bytes())
            self.assertEqual(load_additional_accounts(presets), additional)
            self.assertEqual(load_additional_accounts(presets + additional[:1]), additional[1:])
            save_additional_accounts(presets, [])
            self.assertEqual(load_additional_accounts(presets), ())
