# Report O1 latency alongside paired output agreement

Use summarize(reference, candidate) with sample ID mappings. The reference stores output signatures. Each candidate value is (elapsed milliseconds, output signature). Use the same decoding, matching and timing boundaries for both arms. P95 uses linear interpolation.

O1-96 measured 42 paired G5 samples on O1-07 CPU. A0 and BLOK4 each met 500 ms on 0 samples. BLOK4 matched 42 outputs. Center-only M0 met the deadline on 41 samples but matched only 18 outputs. Total boxes fell from 62 to 36. The short run provides no independent accuracy or DSP evidence. Keep A0 as the reference.

## Reproduce the method checks

Run from the repository root with Python 3.10 or newer. Only the standard library is required. Tests use synthetic inputs. Historical measurements are provided separately from the test fixtures.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/edge_budget -v
```

MIT. No data or model files are included.
