"""Audit public RC1 aggregates without loading images, checkpoints or per-frame traces."""

import argparse
import json
import math
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("evidence.json")
MODELS = ("E22", "WS5", "WS7", "WS8", "WS9", "WS10")
SYSTEMS = ("D3", "WS5")
POLICIES = ("6+0", "4+2", "3+3", "0+6")
STAGES = ("decode", "detector", "tracking", "posture", "segmentation")
LOSSES = ("below_score", "nms", "competition", "localization")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def count(value, label):
    require(type(value) is int and value >= 0, f"Invalid count: {label}")
    return value


def number(value, label):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
            f"Invalid measurement: {label}")
    return value


def unique(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, f"Duplicate field: {name}")
        result[name] = value
    return result


def load(path=SNAPSHOT):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def validate_graphs(graphs):
    for name in ("E22", "C5W", "SEG18"):
        graph = graphs[name]
        layers = graph["layers"]
        require(sum(row[0] == "Conv" for row in layers) == graph["convolutions"],
                f"{name} convolution count")
        require(all(len(row) == 4 and min(row[1:]) > 0 for row in layers), name)
        if name != "C5W":
            require(layers[-1][1:] == graph["output"][1:], f"{name} output shape")
    require(graphs["C5W"]["output"] == [1, 2], "Posture output")
    ws = graphs["WS5"]
    batch, channels, height, width = ws["input"]
    require(ws["strides"] == [8, 16, 32] and batch == 1 and channels == 3, "WS5 input")
    cells = sum((width // s) * (height // s) for s in ws["strides"])
    require(ws["output"] == [1, 5, cells], "Pyramid size")


def board_results(board):
    require((board["frames"], board["clips"], board["maximum_regions"]) == (76, 7, 6),
            "Wrong board sample or region budget")
    require(board["backend"] == "CPUExecutionProvider" and board["threads"] == 4,
            "Unexpected device configuration")
    out = {}
    for name in SYSTEMS:
        run = board["systems"][name]
        tracks = count(run["track_observations"], name)
        require(tracks <= count(run["detections"], name), "More observations than detections")
        for field in ("mask_status", "posture_counts"):
            require(sum(count(v, field) for v in run[field].values()) == tracks,
                    f"{name} {field} denominator")
        slots = count(run["frames_with_mask"], name) * board["maximum_regions"]
        require(run["frames_with_mask"] == board["frames"] - board["clips"] and
                count(run["mask_calls"], name) == run["mask_status"]["accepted"] == slots,
                "Mask calls and accepted masks diverge")
        for stage in (*STAGES, "total"):
            values = run["stages_ms"][stage]
            times = [number(values[k], stage) for k in ("p50", "p95", "p99", "maximum")]
            require(times == sorted(times), f"Unordered {stage} percentiles")
        maximum = run["stages_ms"]["total"]["maximum"]
        misses = {}
        for budget in (500, 1000):
            over = count(run[f"deadline_misses_{budget}"], name)
            require(over <= board["frames"] and (maximum > budget) == (over > 0),
                    "Deadline counts contradict the maximum")
            misses[budget] = over
        require(misses[500] >= misses[1000], "Deadline ordering")
        out[name] = {
            "p95_ms": run["stages_ms"]["total"]["p95"],
            "maximum_ms": maximum,
            "over_ms": misses,
            "largest_stage_p95": max(STAGES, key=lambda s: run["stages_ms"][s]["p95"]),
            "accepted_per_observation": slots / tracks,
        }
    return out


def teacher_results(data):
    refs = data["references"]
    require((data["reference"], data["frames"], refs, data["small"], data["lying"]) ==
            ("partial_teacher", 482, 2685, 135, 346), "Unexpected reference population")
    models = data["models"]
    base = models["WS5"]["fixed"]
    num, den = data["floor"]
    require([num, den] == [base["matched"], base["matched"] + base["unjudged"]]
            == [2024, 3644], "WS5 reference floor drift")
    out = {}
    for name in MODELS:
        model = models[name]
        out[name] = {}
        for mode in ("fixed", "equal"):
            row = model[mode]
            for k in ("matched", "missed", "unjudged", "ignored", "small", "lying"):
                count(row[k], k)
            hit = row["matched"]
            scored = hit + row["unjudged"]
            require(hit + row["missed"] == refs and scored > 0, f"{name} reference balance")
            for group in ("small", "lying"):
                require(row[group] <= min(hit, data[group]), f"{name} {group} hits")
            require(number(row["threshold"], "threshold") <= 1, "Threshold range")
            if mode == "fixed":
                require(row["threshold"] == 0.25, "Fixed threshold drift")
            else:
                # Cross multiply before division. An unjudged box is not a verified error.
                require(hit * den >= num * scored, f"{name} below common floor")
            out[name][mode] = {"matched": hit, "recall": hit / refs,
                               "proxy": hit / scored, "small": row["small"], "lying": row["lying"]}
        for field, group in (("stages", "matched"), ("small_stages", "small")):
            losses = model[field]
            if name == "E22":
                require(losses is None, "E22 has no stage attribution")
                continue
            require(set(losses) == set(LOSSES), "Unknown loss category")
            total = refs if group == "matched" else data[group]
            require(model["fixed"][group] + sum(count(v, field) for v in losses.values()) == total,
                    f"{name} loss balance")
        require(0 <= number(model["ap50_95"], "AP") <= number(model["ap50"], "AP") <= 1,
                "Invalid recorded AP")
        if name in ("WS5", "WS9", "WS10"):
            previous = 0
            require(len(model["curve"]) == 41, "Sampled curve size")
            for recall, proxy in model["curve"]:
                require(previous <= number(recall, "recall") <= 1 and number(proxy, "proxy") <= 1,
                        "Invalid sampled curve")
                previous = recall
    return out


def replay_results(selection, playback, board):
    require(playback["frames"] == 67, "Unexpected local playback length")
    require(all(playback[key] is None for key in ("cpu_ms_all_tracks", "mask_iou", "identity_accuracy")),
            "No all-track device latency or human accuracy measurements")
    out = {}
    for name in SYSTEMS:
        baseline = selection[name]["6+0"]
        candidates = []
        for key in POLICIES:
            row = selection[name][key]
            for field in ("requests", "high_overlap", "pairs", "masked_pairs", "windows",
                          "full", "segments_2s", "segments_with_full"):
                count(row[field], field)
            require(row["high_overlap"] <= row["requests"] == board["systems"][name]["mask_calls"],
                    "Unequal mask request budget")
            for measured, total in (("masked_pairs", "pairs"), ("full", "windows"),
                                    ("segments_with_full", "segments_2s")):
                require(row[measured] <= row[total] == baseline[total], "Changed eligible population")
            require(row["segments_with_full"] <= row["full"] <= row["masked_pairs"],
                    "Impossible window counts")
            if row["full"] == row["windows"]:
                candidates.append(key)
        # Descriptive policy comparison only, never applied to a detector or tracker.
        best = max(candidates, key=lambda k: selection[name][k]["high_overlap"], default=None)
        local = playback[name]
        filled = count(local["previously_missing"], name)
        require(filled <= count(local["accepted"], name) == count(local["observations"], name),
                "Invalid all-track cache accounting")
        out[name] = {"most_overlap_with_all_windows": best, "already_cached": local["accepted"] - filled,
                     "filled_offline": filled, "local_accepted": local["accepted"]}
    require(sum(v["filled_offline"] for v in out.values()) == count(playback["extra_calls"], "extra"),
            "Missing local mask calls")
    return out


def audit(data):
    require(data["protocol"] == "RC1-2026-12-20", "Unknown snapshot")
    history = data["training"]
    require(len(history) == 10, "WS10 training cut")
    for index, (epoch, train, val, score) in enumerate(history, 1):
        require(count(epoch, "epoch") == index and number(score, "trainer AP") <= 1,
                "Training history")
        number(train, "training loss")
        number(val, "validation loss")
    validate_graphs(data["graphs"])
    board = board_results(data["board"])
    teacher = teacher_results(data["teacher"])
    replay = replay_results(data["selection"], data["playback"], data["board"])
    delta = {metric: teacher["WS10"]["equal"][metric] - teacher["WS9"]["equal"][metric]
             for metric in ("matched", "small", "lying")}
    return {"board": board, "teacher": teacher, "ws10_minus_ws9": delta, "replay": replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit derived metrics")
    parser.add_argument("--figures", type=Path, help="write the Turkish SVG plates to a new directory")
    args = parser.parse_args()
    data = load()
    result = audit(data)
    if args.figures:
        from figures import write
        write(data, result, args.figures)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    for name, run in result["board"].items():
        print(f"{name}: O1 P95 {run['p95_ms']:.3f} ms, >500/>1000 ms: "
              f"{run['over_ms'][500]}/{run['over_ms'][1000]} of 76 frames")
    print("WS10 minus WS9 at the same proxy floor:", result["ws10_minus_ws9"])
    for name, row in result["replay"].items():
        print(f"{name}: most overlap with all eligible windows: "
              f"{row['most_overlap_with_all_windows']}, offline mask fills: {row['filled_offline']}")
    print("Coverage only. No human accuracy, all-track board latency or live camera claim.")


if __name__ == "__main__":
    main()
