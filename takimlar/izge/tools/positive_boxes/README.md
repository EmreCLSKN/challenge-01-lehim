# Check positive-only box loss under incomplete annotations

Use positive_loss(rows) with (state, four coordinate residuals) pairs from an already assigned grid. This reference computes mean Smooth L1 with beta one over selected coordinates. Unlabeled and excluded cells contribute to neither term. Resolve conflicts before assignment. The function does not train objectness or implement a detector.

MEDIGNORE-17 found zero change in the original loss when perturbing ignored cells on six synthetic grids. MEDBOX-18-01 trained box regression with frozen backbone and score output on 136 frames and 818 targets. Recorded training loss fell from 0.329986 to 0.243568 over three epochs. This gives no detection accuracy estimate.

## Reproduce the method checks

Run from the repository root with Python 3.10 or newer. Only the standard library is required. Tests use synthetic inputs. Historical measurements are provided separately from the test fixtures.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/positive_boxes -v
```

MIT. No data or model files are included.
