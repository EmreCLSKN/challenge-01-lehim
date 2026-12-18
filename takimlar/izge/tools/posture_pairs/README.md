# Separate persistent posture disagreement from order effects

Pass five mappings keyed by the same crop IDs to compare(baseline, x1, y1, x2, y2). Each maps an ID to a binary decision. Subscripts denote two training orders. Persistent opposition requires all four candidate decisions to differ from B0.

BARN-PERSIST-17 used 3,147 training crops. B0, RegNetX and RegNetY disagreed on 1,975 and 1,972 crops in the two orders. Both candidates opposed B0 in both orders on 1,952 crops. These training diagnostics cannot rank field accuracy. Preserve B0 pending independent labels.

## Reproduce the method checks

Run from the repository root with Python 3.10 or newer. Only the standard library is required. Tests use synthetic inputs. Historical measurements are provided separately from the test fixtures.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/posture_pairs -v
```

MIT. No data or model files are included.
