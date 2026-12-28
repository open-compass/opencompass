import json
import os.path as osp
import tempfile
import unittest
from unittest.mock import patch

from opencompass.datasets.cmb import CMBDataset


class TestCMBDataset(unittest.TestCase):

    @patch('opencompass.datasets.cmb.get_data_path')
    def test_preserves_single_char_options_and_drops_empty_placeholders(
            self, mock_get_data_path):
        val_samples = [
            {
                'id': 1,
                'question': '不能氧化利用脂肪酸的组织是',
                'option': {
                    'A': '脑',
                    'B': '心肌',
                    'C': '骨骼肌',
                    'D': '肝脏',
                    'E': '',
                },
                'answer': 'A',
            },
            {
                'id': 2,
                'question': '下列属于微量元素的是',
                'option': {
                    'A': '铁',
                    'B': '磷',
                    'C': '钙',
                    'D': '钾',
                    'E': '镁',
                },
                'answer': 'A',
            },
        ]
        test_samples = [
            {
                'id': 10,
                'question': '有效氯的价态大于',
                'option': {
                    'A': '-2',
                    'B': '-1',
                    'C': '0',
                    'D': '+2',
                    'E': '   ',
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_get_data_path.return_value = tmpdir
            with open(osp.join(tmpdir, 'val.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(val_samples, f, ensure_ascii=False)
            with open(osp.join(tmpdir, 'test.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(test_samples, f, ensure_ascii=False)

            ds = CMBDataset.load(tmpdir)

        mock_get_data_path.assert_called_once_with(tmpdir, local_mode=True)
        self.assertEqual(ds['val'][0]['option_str'],
                         'A. 脑\nB. 心肌\nC. 骨骼肌\nD. 肝脏')
        self.assertEqual(ds['val'][1]['option_str'],
                         'A. 铁\nB. 磷\nC. 钙\nD. 钾\nE. 镁')
        self.assertEqual(ds['test'][0]['option_str'],
                         'A. -2\nB. -1\nC. 0\nD. +2')
        self.assertEqual(ds['test'][0]['answer'], 'NULL')


if __name__ == '__main__':
    unittest.main()
