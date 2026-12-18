# Guard experimental motion history against gaps and overlaps

Use spans(rows) on one session and one ROI. Supply (call sequence, timestamp in milliseconds, number of boxes covering the center) in arrival order. A missing call, clock rollback or ambiguous occupancy breaks the history. Start a new invocation on reconnect. This offline diagnostic cannot detect a silent identity swap.

DEMO-CUESEQ-18 reduced a misleading 1.2 second span to two 0.3 second spans after a missing call. In DEMO-CUESWAP-18, resetting on visible overlap reduced mixed calls from six to zero but all six persisted when the second detection was missing. These are synthetic checks. Do not infer animal distress or trigger an alert from duration alone.

## Reproduce the method checks

Run from the repository root with Python 3.10 or newer. Only the standard library is required. Tests use synthetic inputs. Historical measurements are provided separately from the test fixtures.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/cue_continuity -v
```

MIT. No data or model files are included.
