# O1 CPU performance

G5 replay, 42 scheduled targets with 12 distinct inputs. Acquisition through event logic, including inference. Measurements are from the existing pipeline.

| Detector / decoder threads | P50 ms | P95 ms | P99 ms | FPS | Within 500 ms |
|---|---:|---:|---:|---:|---:|
| 3 / 2 | 3601.29 | 3644.07 | 3858.37 | 0.277 | 0/42 |
| 4 / 4 | 2821.02 | 2860.87 | 3230.85 | 0.352 | 0/42 |

At 4 / 4, median YOLOX-S inference took 2398.12 ms out of 2516.10 ms across all three models. During a separate 900 s stream, 306 of 1,800 targets ran and 1,494 were skipped. The 2 Hz target remains unmet.

On a separate board, YOLOX-M INT8 assigned 340 nodes to one subgraph. IPC failed before inference. No measured TIDL speedup. Wave5 decode alone improved from 40 to 42 of 42 deadlines after warmup at an added startup cost of 435.66 ms.

![A0 CPU latency percentiles for G5 replay](cpu_latency.svg)
