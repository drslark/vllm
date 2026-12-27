# ReplaySSM FP16x2 experiment

This branch evaluates FP16x2 high and low split MMA for the Mamba2 ReplaySSM path. It is intentionally separate from the TF32x2 implementation and is controlled by `REPLAY_FP16X2_EXPERIMENT` in `selective_state_update_replayssm_spec.py`.

## Scope

The branch applies the same split to three operations.

- Long-history Replay uses an FP16 high and residual pair with residual scale `2048`.
- Chunked Verify projects the FP32 checkpoint with the same split.
- Materialize reuses the FP16x2 Replay path when copying a checkpoint through a ring prefix.

The existing dispatch boundary remains in place. Histories shorter than eight tokens use recurrent Replay. A flush that would overflow the replay window still writes the checkpoint through the recurrent FP32 path. This keeps the experiment focused on the chunked path and avoids changing tracker or commit semantics.

## Numerical method

For an FP32 value `v`, the kernel computes

```text
hi = fp16(v)
lo = fp16((v - fp32(hi)) * 2048)
result = dot(hi, rhs) + dot(lo, rhs) / 2048
```

Both dot products use FP16 operands and the second dot receives the first product as its accumulator. The code does not add a silent range fallback. A non-finite result is therefore visible in validation.

## H200 single-operator validation

The stress matrix covers batch sizes 2, 8, 32 and 64, T values 4, 8, 16 and 32, windows 16, 32 and 64, mixed and uniform replay histories, plus input and state scales from one to `1e5`.

- 28 cases compiled and completed.
- No non-finite output at the normal and actual-shaped ranges.
- Synthetic `x=1e4`, `x=1e5` and `state=1e5` produced non-finite Verify output.
- The largest finite relative output error in the matrix was `2.49e-7`. The largest finite state error was `1.56e-7`.

The raw stress result is stored at `D:\profilings\replayssm-chunked-verify\continuous\1227-fp16x2-branch\fp16x2-branch-stress.json`.

## H200 single-operator performance

The comparison uses identical CUDA Graph inputs and the same Triton harness. FP16x2 is faster when Verify dominates and Replay history is short. It becomes slower as the replay prefix approaches the window limit.

| Shape and history | FP16x2 versus TF32x2 |
| --- | ---: |
| B8, T4, history 0 | -33.28% |
| B8, T4, history 8 | -20.61% |
| B64, T4, history 16 | +67.89% |
| B32, T16, history 16 | -15.14% |
| B32, T16, history 32 | +91.60% |
| B64, T16, mixed history | +32.56% |

Negative values mean lower kernel time. The complete CSV is at `D:\profilings\replayssm-chunked-verify\continuous\1227-fp16x2-branch\perf.csv`.

## Nemotron 3.5 Lightning TP1 check

The model used MTP3, CUDA Graphs, `max-model-len=16384`, natural EOS and temperature zero. Each row contains the same 16 GSM8K questions on a separate FP16x2 or TF32x2 TP1 service. Thinking was measured separately.

| Mode | Batch | FP16x2 throughput | TF32x2 throughput | FP16x2 acceptance | TF32x2 acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking off | 2 | 707 | 701 | 81.54% | 81.78% |
| Thinking off | 8 | 1115 | 1067 | 82.39% | 82.51% |
| Thinking off | 16 | 1838 | 1745 | 84.00% | 82.12% |
| Thinking on | 2 | 706 | 678 | 75.97% | 77.62% |
| Thinking on | 8 | 829 | 1205 | 77.06% | 77.58% |
| Thinking on | 16 | 993 | 953 | 76.27% | 76.21% |

Output lengths changed between runs, especially with thinking enabled. The end-to-end throughput rows therefore show observed service behavior and do not isolate the kernel. Correct counts ranged from 15/16 to 16/16 in both variants. The raw responses are under the same `D:\profilings\replayssm-chunked-verify\continuous\1227-fp16x2-branch` directory.

## Decision rule

This branch is useful for continued testing and for workloads where short replay history dominates. The current data does not support making FP16x2 the unconditional default. A follow-up should add a history-aware dispatch that keeps TF32x2 for long replay prefixes after the threshold and retains FP16x2 only where the measured Verify benefit exceeds its replay cost. Any default change also needs a longer real-model sample and a non-finite guard policy.
