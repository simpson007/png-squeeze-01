# png-squeeze-01

[![png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/simpson007/png-squeeze-01/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

Lossless PNG re-encoder for the [png-squeeze-01-run-20261127](https://make.fun/bounty/png-squeeze-01-run-20261127) bounty on make.fun: it reads eight 1280×720 RGBA screenshots and rewrites each as the smallest lossless PNG it can, in one 60-second run.

## How it works

`main.ts` (Node 22, no dependencies) runs one pipeline per image:

1. **Decode** the stored input PNG (colour type 6, unfiltered rows).
2. **Representation choice** — palette (≤256 colours, with tRNS), grey, grey+alpha, RGB, or RGBA — ranked by the per-row min-entropy filtered stream compressed at zlib level 6.
3. **Filtering** — one pass computes all five PNG filters per row; candidates are the per-row min-entropy stream plus fixed-filter (None, Up, Paeth) streams, ranked at zlib level 6; the winner is re-encoded at zlib level 9 (plus a Z_FILTERED try).
4. **Optimal-parsing deflate** — a from-scratch encoder (hash-chain LZ77 with 3-byte and 4-byte chains plus previous-row candidates, DP optimal parsing with iterative Huffman cost refinement, length-limited Huffman codes, whole-stream and 96 KiB block variants) re-encodes the winning stream; the smaller of the two PNGs is kept.

Everything is deterministic: fixed parameters, no clock, no randomness, no environment input — two runs write byte-identical outputs.

## Practice score

| | score |
|---|---|
| this entry (v4) | **737,673** / 1,000,000 |
| house baseline (fixed-paeth 1.0.0) | 420,399 |

8/8 instances answered, all valid, deterministic. Practice runtime ≈ 37 s of the 60 s wall.

## Run it

```sh
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> node main.ts
```

Reads `<input-dir>/<id>/image.png`, writes `<output-dir>/<id>/image.png`.

## Licence

MIT — see [LICENSE](LICENSE).
