# Qwen4-35B-A3B: optional draft packs

Build an independent draft pack from the directory containing `config.json` and `model.safetensors`:

```sh
python tools/convert/convert.py --drafter DIR --out draft.caldera
bin/basalt serve --model target.caldera --drafter dspine2 --draft-model /absolute/path/to/draft.caldera --kv int8 --spec 8 --suffix-draft 0
```

Use `dflash2` instead with a DFlash 2 pack. `draft-model` is an engine flag: use an absolute path in a server config. A separate pack contains only `meta` and the selected section. Without `--draft-model` the loader reads the named section of the target as before. To append instead, use `--drafter DIR --into COPY.caldera --undo-dir NEW_DIR`.

The experimental `dspine2` section contains the original BF16/F32/I64 safetensors from `tencent/Qwen4-35B-A3B-DSpine2-b8`. `meta.dspine2.tensors` maps tensor names to section-relative byte offsets, sizes, shapes and dtypes. The converter checks the published checkpoint digest. This is not a DFlash 2 layout. The target needs native token embeddings and either a Q8_0 (planes) or a native Q6_K output head. Use one GPU, one request at a time, resident INT8 KV and an eight-token verify window. No draft is selected automatically for a DSpine2-only pack.

The b8 forward uses the last kept row, three rows of GDN input history and the target's committed state. The five QSA readers reuse the target indexer's scores; long contexts use 1536 sparse and 512 local cells. GDN updates are private to a draft. The two bridge hops and causal tail use the target's head. For Q6_K the fixed bridge rows are gathered once at bind and the tail rows are read directly from the head after each shortlist. Proposals are greedy; use temperature zero for comparisons. The target still verifies every proposed token. The reference is Tencent/DSpine's Qwen4 implementation; FP32 intermediate arithmetic and a quantized target do not imply identical proposals to the BF16 reference.

`--exp dspine_q8=1` rounds only the private upload copy of the draft MLP gate/up, QSA query and GDN z projections to Q8_0 planes. These 18 matrices use Q8_1 activations at inference. Other draft tensors, the target and the files on disk are unchanged. The private GPU upload compacts the 18 rounded matrices and aligns their planes to 16 bytes, saving about 210 MiB. The original file offsets and the BF16 upload are unchanged. Leave the flag unset for BF16. Recheck acceptance and generation speed for each workload before opting in.

On supported x86 CPUs, Q5_K rows use AVX-512VL/VNNI even on a single token. The CPU unpacks their scales and minima together and rotates each high bit into place. Q6_K rows, including single-token experts, use 512-bit VNNI and fold the integer lanes before the same floating-point reduction as AVX2. For a Windows CPU with multiple L3 caches, `--exp qwen_l3=1` tests separate worker queues for these decode experts. It pins pool workers to cache groups, not the entire process; the default is a shared queue. This setting does not change the pack or the draft precision.

On gfx1100, the decode router groups VRAM entries with a parallel prefix scan. Wide QSA and vocabulary selections unroll the threshold count, preserving their tie order. During a draft the host can rank the next expert swaps before the result copy; the existing input snapshot check still decides whether to reuse the ranking. For single-GPU adaptive serving, `--exp qwen_mirror=1` asks the resident planner to keep RAM copies of additional GPU experts where the budget allows. This can reduce eviction traffic but consumes more pinned memory and does not guarantee faster generation. It does not change the weights or the verification rule.
