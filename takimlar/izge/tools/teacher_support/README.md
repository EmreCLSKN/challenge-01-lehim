# Bound teacher weights within camera and class groups

Use weights(rows) with (camera group, training label, out-of-fold probability of that label) tuples. Fit the teacher without the target dependency group. The caller must verify fold isolation. The multiplier is one plus half the deviation from the cell mean.

MN3S-GW-E4-01 used 24 camera and label cells. Preserving total coefficient mass cannot guarantee equal gradient contributions. Hard but correct samples may lose influence. Teacher support is not a human reference.

## Reproduce the method checks

Run from the repository root with Python 3.10 or newer. Only the standard library is required. Tests use synthetic inputs. Historical measurements are provided separately from the test fixtures.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/teacher_support -v
```

MIT. No data or model files are included.
