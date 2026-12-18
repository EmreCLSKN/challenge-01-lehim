# Audit split leakage before counting training frames

Use audit(rows) on normalized metadata. Each original needs a split, a stable source key, a dependency group and an explicit acceptance flag. Reviews and revisions add no frames. Resolve superseded records upstream. Mixed splits fail closed, including related sources with different keys.

MED-SCOPE-18 counted 198 originals plus 42 new sources and 2,484 boxes. Zero frames had full acceptance at that checkpoint. Task-specific positive-box training has separate criteria. The counter cannot grant rights or detect unrecorded near duplicates.

## Reproduce the method checks

Run from the repository root with Python 3.10 or newer. Only the standard library is required. Tests use synthetic inputs. Historical measurements are provided separately from the test fixtures.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/split_audit -v
```

MIT. No data or model files are included.
