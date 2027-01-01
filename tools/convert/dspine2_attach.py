"""Attach the released Tencent Qwen4-35B-A3B-DSpine2-b8 checkpoint, without requantizing it."""
import hashlib
import json
from pathlib import Path

from dfly_attach import die, read_header
from model_file import ModelFile, append_section

SHA256 = 'a2fce3be9c800aac4d8e429abcf5898e362614666bbd4d1337a045e5ee6b1af2'


def check_layout(meta):
    g = meta.get('gguf_kv') or {}
    dims = {'block_count': 40, 'embedding_length': 2048, 'attention.key_length': 256,
            'attention.value_length': 256, 'attention.head_count': 16, 'attention.head_count_kv': 2,
            'attention.indexer.top_k': 2048, 'rope.dimension_count': 64, 'rope.freq_base': 10000000,
            'ssm.state_size': 128, 'ssm.group_count': 16, 'ssm.time_step_rank': 32, 'ssm.inner_size': 4096,
            'attention.recurrent_layers': [True, True, True, False] * 10}
    if (g.get('general.architecture') != 'qwen4exp' or len(g.get('tokenizer.ggml.tokens', [])) != 248320
            or any(g.get('qwen4exp.' + k) != v for k, v in dims.items())
            or meta.get('tensors', {}).get('output.weight', {}).get('type') not in ('Q8_0', 'Q6_K')):
        die('DSpine2-b8 requires Qwen4-35B-A3B with a Q8_0 or Q6_K head')


def dspine2_record(src, cfg):
    expected = {'version': 2, 'block_size': 8, 'num_proposals': 7, 'target_layer_ids': [19, 23, 27, 31, 35],
                'qsa_target_layers': [23, 27, 31, 35, 39], 'gdn_layer_map': [None, None, 34, 34, 38],
                'gdn_modes': ['none', 'none', 'readonly', 'inblock_wy', 'inblock_wy'],
                'k_sel': 2048, 'w_loc': 512, 'qsp_hop_layers': [3, 4], 'pass1_topk_cand': 1024}
    layout = cfg.get('dspine2_config')
    if not isinstance(layout, dict) or any(layout.get(k) != v for k, v in expected.items()):
        die('unsupported DSpine2 layout')
    # shortcut: only the published b8 layout; validate tensor shapes individually for other releases.
    if not src.is_file():
        die(f'missing input: {src}')
    with src.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA256:
            die('expected the original Tencent Qwen4-35B-A3B-DSpine2-b8 model.safetensors')
    head, base = read_header(src)
    tensors = {}
    for name, t in head.items():
        lo, hi = t['data_offsets']
        tensors[name] = dict(offset=base + lo, bytes=hi - lo, dtype=t['dtype'], shape=t['shape'])
    return dict(section='dspine2', format='safetensors', block=8, tensors=tensors, sha256=SHA256)


def add_dspine2(a, cfg, source_record):
    if not Path(a.into).is_file():
        die(f'missing input: {a.into}')
    pack = ModelFile(a.into)
    meta = json.loads(pack.read('meta'))
    if 'dspine2' in pack.names() or 'dspine2' in meta:
        die('pack already contains DSpine2')
    check_layout(meta)
    src = Path(a.drafter) / 'model.safetensors'
    meta['dspine2'] = dspine2_record(src, cfg)
    meta.setdefault('sources', []).append(source_record(src))
    try:
        data = json.dumps(meta, ensure_ascii=False, separators=(',', ':')).encode()
        append_section(a.into, 'dspine2', str(src), data, a.undo_dir, expected_sha256=SHA256)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    after = ModelFile(a.into)
    if not after.verify('dspine2') or not after.verify('meta'):
        die('section verification failed; use --roll-back')
    print(f'done: {a.into}: DSpine2-b8, {len(meta["dspine2"]["tensors"])} tensors')
