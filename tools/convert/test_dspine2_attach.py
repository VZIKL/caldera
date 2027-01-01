"""Standalone and embedded draft records must map the same bytes; reject other layouts before writing."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_file import ModelFile, ModelWriter, undo_append
import convert
import dflash2_attach as df
import dspine2_attach as ds


class DraftPack(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.cfg = {'architectures': ['Qwen4DSpine2DraftModel'], 'dspine2_config': {
            'version': 2, 'block_size': 8, 'num_proposals': 7, 'target_layer_ids': [19, 23, 27, 31, 35],
            'qsa_target_layers': [23, 27, 31, 35, 39], 'gdn_layer_map': [None, None, 34, 34, 38],
            'gdn_modes': ['none', 'none', 'readonly', 'inblock_wy', 'inblock_wy'], 'k_sel': 2048,
            'w_loc': 512, 'qsp_hop_layers': [3, 4], 'pass1_topk_cand': 1024}}
        (self.d/'config.json').write_text(json.dumps(self.cfg))
        header = json.dumps({'bridge.core_ids': {'shape': [1], 'dtype': 'I64', 'data_offsets': [0, 8]}}).encode()
        self.src = self.d/'model.safetensors'
        self.src.write_bytes(struct.pack('<Q', len(header)) + header + bytes(8))
        self.side = self.d/'side.caldera'

    def convert(self, *args):
        with patch.object(sys, 'argv', ['convert.py', '--drafter', str(self.d), *map(str, args)]):
            convert.main()

    def test_conflicting_options_do_not_write(self):
        for args in [('--out', self.side, '--force'), ('--out', self.side, '--mmproj', 'unused'),
                     ('--into', self.side, '--undo-dir', self.d/'undo', '--dry-run')]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                self.convert(*args)
            self.assertEqual(e.exception.code, 2)
            self.assertFalse(self.side.exists())

    def test_source_changed_after_validation(self):
        original = self.src.read_bytes()
        def change_source(path):
            path.write_bytes(original[:-1] + b'X')
            return str(path)

        target = self.d/'target.caldera'
        writer = ModelWriter(target)
        writer.add_bytes('meta', b'{}')
        writer.close()
        before = target.read_bytes()
        with patch.object(ds, 'SHA256', hashlib.sha256(original).hexdigest()), \
                patch.object(convert, 'source_record', change_source), patch.object(ds, 'check_layout'):
            with self.assertRaisesRegex(SystemExit, 'digest changed'):
                self.convert('--out', self.side)
            self.assertFalse(self.side.exists())
            self.assertFalse(list(self.d.glob('*.partial')))
            self.src.write_bytes(original)
            with self.assertRaisesRegex(SystemExit, 'digest changed'):
                self.convert('--into', target, '--undo-dir', self.d/'undo')
            self.assertEqual(target.read_bytes(), before)

    def test_concurrent_writer_wins(self):
        def other_writer(path):
            self.side.write_bytes(b'other writer')
            return str(path)

        with patch.object(ds, 'SHA256', hashlib.sha256(self.src.read_bytes()).hexdigest()):
            with self.assertRaisesRegex(SystemExit, 'exists'):
                df.write_draft_pack(self.d, self.side, other_writer)
        self.assertEqual(self.side.read_bytes(), b'other writer')
        self.assertFalse(list(self.d.glob('*.partial')))

    def test_dflash2_staging(self):
        (self.d/'config.json').write_text(json.dumps({'architectures': ['DFlash2DraftModel']}))
        self.src.write_bytes(bytes(64))
        rec = {'section': 'dflash2', 'tensors': {'fc.weight': {'shape': [1, 32], 'offset': 0, 'bytes': 64}}}
        with patch.object(df, 'dflash2_record', return_value=rec) as record:
            self.convert('--out', self.side)
            self.assertEqual(record.call_args.args[2:], (2048, 248320, 40))
        pack = ModelFile(self.side)
        self.assertEqual(set(pack.names()), {'meta', 'dflash2'})
        self.assertEqual(len(pack.read('dflash2')), 34)
        self.assertEqual(json.loads(pack.read('meta'))['dflash2']['tensors']['fc.weight']['type'], 'Q8_0')
        self.assertFalse(list(self.d.glob('.dflash2-*')))

    def test_bad_input(self):
        with self.assertRaisesRegex(SystemExit, 'original Tencent'):
            df.write_draft_pack(self.d, self.side, str)
        self.assertFalse(self.side.exists())
        self.cfg['dspine2_config']['gdn_layer_map'][2] = 35
        with self.assertRaisesRegex(SystemExit, 'layout'):
            ds.dspine2_record(self.src, self.cfg)
        with self.assertRaisesRegex(SystemExit, 'Qwen4'):
            ds.check_layout({'gguf_kv': {'general.architecture': 'qwen35'}})

    def test_output_head(self):
        kv = {'general.architecture': 'qwen4exp', 'tokenizer.ggml.tokens': [None] * 248320,
              'qwen4exp.block_count': 40, 'qwen4exp.embedding_length': 2048,
              'qwen4exp.attention.key_length': 256, 'qwen4exp.attention.value_length': 256,
              'qwen4exp.attention.head_count': 16, 'qwen4exp.attention.head_count_kv': 2,
              'qwen4exp.attention.indexer.top_k': 2048, 'qwen4exp.rope.dimension_count': 64,
              'qwen4exp.rope.freq_base': 10000000, 'qwen4exp.ssm.state_size': 128,
              'qwen4exp.ssm.group_count': 16, 'qwen4exp.ssm.time_step_rank': 32,
              'qwen4exp.ssm.inner_size': 4096, 'qwen4exp.attention.recurrent_layers': [True, True, True, False] * 10}
        def check(fmt):
            ds.check_layout({'gguf_kv': kv, 'tensors': {'output.weight': {'type': fmt}}})
        check('Q6_K')
        check('Q8_0')
        with self.assertRaisesRegex(SystemExit, 'head'):
            check('Q4_K')

    def test_roundtrip(self):
        target = self.d/'original.caldera'
        writer = ModelWriter(target)
        writer.add_bytes('meta', b'{}')
        writer.add_bytes('experts', b'unchanged')
        writer.close()
        before = target.read_bytes()
        undo_dir = str(self.d/'undo')
        with patch.object(ds, 'SHA256', hashlib.sha256(self.src.read_bytes()).hexdigest()):
            self.convert('--out', self.side)
            packed = self.side.read_bytes()
            with self.assertRaisesRegex(SystemExit, 'exists'):
                df.write_draft_pack(self.d, self.side, str)
            self.assertEqual(self.side.read_bytes(), packed)
            with patch.object(ds, 'check_layout'):
                self.convert('--into', target, '--undo-dir', undo_dir)
        side, embedded = ModelFile(self.side), ModelFile(target)
        self.assertEqual(set(side.names()), {'meta', 'dspine2'})
        self.assertEqual(side.read('dspine2'), self.src.read_bytes())
        self.assertEqual(side.read('dspine2'), embedded.read('dspine2'))
        self.assertEqual(json.loads(side.read('meta')), json.loads(embedded.read('meta')))
        self.assertEqual(embedded.read('experts'), b'unchanged')
        undo_append(str(target), undo_dir)
        self.assertEqual(target.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
