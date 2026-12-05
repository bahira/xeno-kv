# XENO KV

KV-cache compression and pruning for transformers: RoPE-aware compression,
Hölder-bound page pruning, semantic eviction and lazy tensor paging.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## The pieces

| File | What | Status |
|---|---|---|
| `xeno_rope_kv.c` | RoPE KV in BF16, per-dimension AR(2), phi+ZigZag, tANS-11 | runs here: 56.28%, `memcmp=OK` |
| `xeno_system.c` | RoPE-KV at T=32768 (73.39%, 508/512 pages pruned) + trained-draft acceptance | runs here |
| `features/07_kv_semantic_eviction.c` | FIFO vs exponent-norm eviction under a 64K->4K budget | runs here: 0/10 vs 10/10 recall |
| `features/08_lazy_safetensors.c` | SIGSEGV demand paging of a compressed tensor | Linux-only (`mmap`) |
| `xeno_next_89.c` | Lazy-Safetensors + 3DGS packer from the Linux run | external reference |

## Why Hölder pruning is exact

For a query `Q` and a KV page `K` with per-coordinate max unbiased exponent
`e_d`, `|<Q,K>| < sum_d |Q_d| * 2^(e_d+1)`. If that bound is below the running
threshold, the page cannot win the softmax and is skipped with **zero false
negatives**. The measured pruning is a property of the bound plus a threshold,
not a heuristic on the values.

## Measured here (2C/4T Windows, MinGW)

```
xeno_rope_kv : 56.28% | Enc 102.6 MiB/s | Dec 436.4 MiB/s | memcmp=OK
xeno_system  : KV 73.39% | Pruned 508/512 pages (99.2%) | FalsePruned=0
kv_eviction  : FIFO recall 0/10 vs ExpNorm 10/10
```

Re-verified on this machine (WSL Ubuntu, gcc 13.3, 2 cores) -- every piece runs:

```
xeno_rope_kv             : 56.28% | memcmp=OK
xeno_system              : KV 73.39% | Pruned 508/512 (99.2%) | FalsePruned=0
features/07              : FIFO_Recall@10=0/10 vs XENO_ExpNorm=10/10
features/08              : Accessed=200/2048 (9.8%) | PageFaults=200 | memcmp=OK
xeno_next_89             : #8 same, #9 3DGS Raw=28.00 MB -> 20.44 MB (73.00%) | memcmp=OK
```

Throughputs vary with load; the ratios, page counts and `memcmp` do not.
Build notes: `xeno_common.h` comes from the XENO-2765 tree
(`usecases/part3`), and `features/08` plus `xeno_next_89.c` need `xeno.h`
(`usecases/part3/external`, copied next to the source for the `../xeno.h`
include) and `-fopenmp`.

## Honest limits

- The 99.2% pruning is measured on smooth KV with four injected outlier pages;
  on homogeneous KV the exponent bound pruned **0/512** pages. It depends on
  attention-sink structure.
- `FalsePruned=0` is measured against the threshold `global_max - 0.5`, not
  against a bit-exact lossless guarantee.
- AR(2) over 32768 steps accumulates BF16 rounding; the rotation form is tighter.
- Lazy-Safetensors needs POSIX `mmap`/`signals`.

## Build

```bash
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -I. xeno_rope_kv.c -lm -o rope_kv
```

## License

MIT.
