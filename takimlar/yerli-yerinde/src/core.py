"""Yerli Yerinde camera geometry, one-shot descriptors and localized decisions."""
from dataclasses import dataclass
import math
from pathlib import Path
import threading

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = tuple(f"{row}{col}" for row in "ABC" for col in "1234")
STATES = ("ok", "missing", "extra", "wrong")
MARKERS = {7: (9, 9), 13: (268, 9), 27: (268, 181), 41: (9, 181)}
THRESHOLD = .20
_SHAPE_Y, _SHAPE_X = np.mgrid[0:58, 0:58].astype(np.float32)
_ARUCO_LOCAL = threading.local()
_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.05)
cv2.setNumThreads(2)


def _detect_markers(gray):
    ar = getattr(cv2, "aruco", None)
    if ar is None:
        raise ValueError("ArUco desteği yok. Projenin OpenCV sürümünü kurun.")
    det = getattr(_ARUCO_LOCAL, "detector", None)
    dic = getattr(_ARUCO_LOCAL, "dictionary", None)
    if dic is None:
        dic = ar.getPredefinedDictionary(ar.DICT_4X4_50)
        _ARUCO_LOCAL.dictionary = dic
        if hasattr(ar, "ArucoDetector"):
            det = ar.ArucoDetector(dic)
            _ARUCO_LOCAL.detector = det
    if det is not None:
        corners, ids, _ = det.detectMarkers(gray)
    else:
        corners, ids, _ = ar.detectMarkers(gray, dic)
    return corners, ids


def _align_from_corners(bgr_frame, corners, ids):
    found = {}
    for idx, points in zip([] if ids is None else ids.flatten(), corners):
        if idx in MARKERS:
            if idx in found:
                raise ValueError("Karede yalnızca bir altlık olmalı.")
            found[idx] = points.reshape(4, 2)
    if len(found) != 4:
        raise ValueError(f"Dört köşe işaretini görünür tutun ({len(found)}/4).")
    src, dst = [], []
    for idx, (x, y) in MARKERS.items():
        src.extend(found[idx])
        dst.extend([(x, y), (x+20, y), (x+20, y+20), (x, y+20)])
    src = np.float32(src)
    dst = (np.float32(dst) - np.float32([38.5, 22.5])) * (192 / 55.)
    perimeter = np.float32([found[idx].mean(0) for idx in MARKERS])
    if not cv2.isContourConvex(perimeter) or cv2.contourArea(perimeter, oriented=True) < 60000:
        raise ValueError("Altlığı kameraya yaklaştırın ve açıya dikkat edin.")
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None or not np.isfinite(h).all():
        raise ValueError("Altlık düz bir yüzeyde olmalı.")
    err = cv2.perspectiveTransform(src[None], h)[0] - dst
    if np.linalg.norm(err, axis=1).max() > 9:
        raise ValueError("Hizalama kararsız. Altlığı düzeltin.")
    result = cv2.warpPerspective(bgr_frame, h, (768, 576), flags=cv2.INTER_LINEAR)
    # The unprinted rings inside each cell should remain visible, even on occupied cells.
    tiles = cut(result)
    edges = np.concatenate([tiles[:, :3], tiles[:, -3:], tiles.transpose(0, 2, 1, 3)[:, :3],
                            tiles.transpose(0, 2, 1, 3)[:, -3:]], axis=1).mean(3)
    level = np.median(edges, axis=(1, 2))
    if level.min() < 70 or (edges < level[:, None, None] * .73).mean((1, 2)).max() > .13:
        raise ValueError("Göz sınırları kapalı veya ışık yetersiz. Parçaları ortalayın.")
    return result


def read_bgr(path):
    """Use pathlib for Windows paths containing characters outside the active code page."""
    source = Path(path)
    data = np.frombuffer(source.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Okunamayan görüntü: {source.name}")
    return image


def align(bgr_frame):
    """Read all four known markers and warp the measured A4 plane to 4x3 cells."""
    if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError("Kameradan geçerli renkli kare alınamadı.")
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]
    if max(h_img, w_img) > 640:
        sw, sh = w_img // 2, h_img // 2
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        c_corners, c_ids = _detect_markers(small)
        if c_ids is not None:
            flat_ids = [int(i) for i in c_ids.flatten() if int(i) in MARKERS]
            if len(flat_ids) == 4 and len(set(flat_ids)) == 4:
                sx, sy = w_img / float(sw), h_img / float(sh)
                refined = []
                for pts in c_corners:
                    p = pts.reshape(4, 2).astype(np.float32)
                    p[:, 0] *= sx
                    p[:, 1] *= sy
                    p = cv2.cornerSubPix(gray, p, (5, 5), (-1, -1), _SUBPIX_CRITERIA)
                    refined.append(p.reshape(1, 4, 2))
                try:
                    return _align_from_corners(bgr_frame, refined, c_ids)
                except ValueError:
                    pass
    corners, ids = _detect_markers(gray)
    return _align_from_corners(bgr_frame, corners, ids)


def cut(grid):
    if grid is None or grid.ndim != 3 or grid.shape[2] != 3 or grid.size == 0:
        raise ValueError("Geçersiz altlık görüntüsü.")
    method = cv2.INTER_LINEAR if grid.shape[1] < 288 else cv2.INTER_AREA
    small = cv2.resize(grid, (288, 216), interpolation=method)
    return small.reshape(3, 72, 4, 72, 3).transpose(0, 2, 1, 3, 4).reshape(12, 72, 72, 3)[:, 4:68, 4:68]


def prepare(grid):
    """Estimate per-cell paper colour, excluding the centre and the printed boundary."""
    cells = cut(grid).astype(np.float32)
    # Fit smooth paper brightness across each tile using four visible margins.
    # Robust medians keep a dark lead or one hot pixel from tinting the whole cell.
    vertical = np.median(cells[:, [1, 2, 3, 60, 61, 62], ::3, :].reshape(12, 2, -1, 3), axis=2)
    horizontal = np.median(cells[:, ::3, [1, 2, 3, 60, 61, 62], :].transpose(0, 2, 1, 3)
                           .reshape(12, 2, -1, 3), axis=2)
    center = (vertical.mean(1) + horizontal.mean(1)) * .5
    ramp = np.linspace(-.5, .5, 64, dtype=np.float32)
    x = (horizontal[:, 1] - horizontal[:, 0])[:, None, None] * ramp[None, None, :, None]
    y = (vertical[:, 1] - vertical[:, 0])[:, None, None] * ramp[None, :, None, None]
    cells /= np.maximum(center[:, None, None] + x + y, 40.)
    rgb = cells.reshape(3, 4, 64, 64, 3).transpose(0, 2, 1, 3, 4).reshape(192, 256, 3)[:, :, ::-1]
    return np.ascontiguousarray(np.minimum(rgb, 1.).transpose(2, 0, 1)[None])


@dataclass
class Code:
    occupied: np.ndarray
    features: np.ndarray
    ink: np.ndarray | None = None


def _tidl_ready():
    if not any((ROOT/"model"/"artifacts").glob("*tidl_net.bin")):
        return False
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    if "TIDLExecutionProvider" not in ort.get_available_providers():
        return False
    from tidl import runtime_access_check
    access_ok, _ = runtime_access_check()
    return access_ok


class Engine:
    def __init__(self, backend="auto", *, model=None):
        if backend not in ("auto", "opencv", "cpu", "tidl"):
            raise ValueError("Motor auto, opencv veya tidl olmalı.")
        self.lock = threading.Lock()
        if model is not None and backend not in ("opencv", "cpu"):
            raise ValueError("Özel model denemesi için opencv motoru gerekli.")
        if backend == "tidl" or (backend == "auto" and _tidl_ready()):
            from tidl import Tidl
            self.accelerator = Tidl()
            self.name = "TIDL EP"
        else:
            self.accelerator = None
            binary = Path(model or ROOT/"model"/"yerli-yerinde.onnx").read_bytes()
            self.net = cv2.dnn.readNetFromONNX(np.frombuffer(binary, dtype=np.uint8))
            if int(cv2.__version__.split(".")[0]) == 4:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.name = "OpenCV CPU"

    def encode(self, grid):
        x = 1. - prepare(grid)
        with self.lock:
            if self.accelerator is not None:
                out = self.accelerator.run(x)
            else:
                self.net.setInput(x)
                out = self.net.forward()
        if out.shape != (1, 32, 3, 4) or not np.isfinite(out).all():
            raise RuntimeError("Beklenmeyen model çıktısı.")
        data = out[0].reshape(32, 12).T
        vectors = data[:, 1:]
        unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-7)
        return Code(data[:, 0].copy() > 0, unit, x[0])


def permutation_cycles(dist, present, seen):
    """Find closed permutation cycles (k >= 2) of uniquely, clearly matched occupied slots.

    Each directed edge a -> b means reference slot a's part is currently in slot b.
    Every edge must be the unique mutual argmin in both row and column across all
    occupied slots, with low distance and clear margin over every competing candidate.
    Cycles are rotated to start at their alphabetically smallest slot and sorted by it.
    """
    n = len(present)
    if n < 2:
        return []
    valid = present[:, None] & seen[None, :]
    costs = np.where(valid, dist, np.inf)
    row = costs.argmin(axis=1)
    col = costs.argmin(axis=0)
    row_next = np.partition(costs, 1, axis=1)[:, 1]
    col_next = np.partition(costs, 1, axis=0)[1, :]
    nxt = {}
    for a in range(n):
        if not (present[a] and seen[a]):
            continue
        b = int(row[a])
        if b == a or not (present[b] and seen[b]) or col[b] != a or not valid[a, b]:
            continue
        d = float(costs[a, b])
        if d <= .08 and 3 * d + .03 < float(min(row_next[a], col_next[b])):
            nxt[a] = b
    cycles = []
    visited = set()
    for start in sorted(nxt):
        if start in visited:
            continue
        path = []
        pos = {}
        cur = start
        while cur in nxt and cur not in visited and cur not in pos:
            pos[cur] = len(path)
            path.append(cur)
            cur = nxt[cur]
        if cur in pos:
            cycle = path[pos[cur]:]
            if len(cycle) >= 2:
                first = min(range(len(cycle)), key=lambda idx: cycle[idx])
                cycles.append(tuple(cycle[first:] + cycle[:first]))
        visited.update(path)
    cycles.sort(key=lambda cycle: cycle[0])
    return cycles


def cycle_swaps(cycle):
    """Return k-1 ordered slot swaps that resolve cycle c0 -> c1 -> ... -> c_{k-1} -> c0."""
    return [(cycle[i], cycle[i + 1]) for i in range(len(cycle) - 1)]


def reciprocal_swaps(dist, present, seen):
    """Yield mutually preferred 2-slot exchanges (compatibility wrapper over permutation_cycles)."""
    for cycle in permutation_cycles(dist, present, seen):
        if len(cycle) == 2:
            yield cycle[0], cycle[1]


def classify(ref, now, threshold=THRESHOLD):
    distances = np.clip(1. - ref.features @ now.features.T, 0., 2.)
    present, seen = ref.occupied, now.occupied
    labels = np.select([present & ~seen, ~present & seen,
                        present & seen & (distances.diagonal() > threshold)], [1, 2, 3], default=0)
    for cycle in permutation_cycles(distances, present, seen):
        labels[list(cycle)] = 3
    return labels, distances


def _cell_shape(ink, slot):
    """Cheap shift/rotation/lighting-tolerant radial shape summary of one white-balanced 64x64 cell."""
    r, c = divmod(slot, 4)
    crop = ink[:, r * 64 + 3 : r * 64 + 61, c * 64 + 3 : c * 64 + 61]
    m = np.clip(crop, 0.0, 1.0).max(axis=0)
    ring = np.concatenate([m[:3].ravel(), m[-3:].ravel(), m[3:-3, :3].ravel(), m[3:-3, -3:].ravel()])
    bg = float(np.percentile(ring, 85))
    excess = np.maximum(m - bg, 0.0)
    peak = float(np.percentile(excess, 98.5))
    if peak < 0.06:
        return None
    rel = excess / peak
    w = np.maximum(rel - 0.22, 0.0)
    mass = float(w.sum())
    if mass < 1.0:
        w = np.maximum(rel - 0.08, 0.0)
        mass = float(w.sum())
    if mass < 1e-3:
        return None
    cy = float((w * _SHAPE_Y).sum() / mass)
    cx = float((w * _SHAPE_X).sum() / mass)
    rad = np.hypot(_SHAPE_X - cx, _SHAPE_Y - cy)
    r_rms = math.sqrt(max(1e-4, float((w * rad * rad).sum() / mass)))
    ub = np.clip(np.rint((rad / r_rms) * 10.0).astype(np.int32), 0, 24)
    updf = np.bincount(ub.ravel(), weights=w.ravel(), minlength=25).astype(np.float32)
    ucdf = np.cumsum(updf / max(float(updf.sum()), 1e-6))
    pos = np.clip(rad * 0.25, 0.0, 6.999)
    lo = pos.astype(np.int32)
    frac = pos - lo
    srad = np.bincount(lo.ravel(), weights=(w * (1.0 - frac)).ravel(), minlength=8).astype(np.float32)
    srad += np.bincount((lo + 1).ravel(), weights=(w * frac).ravel(), minlength=8).astype(np.float32)
    srad /= max(float(np.linalg.norm(srad)), 1e-6)
    return ucdf, srad


def _shape_gap(a, b):
    if a is None or b is None:
        return 0.0, 0.0
    uw1 = float(np.abs(a[0] - b[0]).sum()) * 0.1
    srad = 1.0 - float(np.dot(a[1], b[1]))
    return uw1, srad


def compare(ref, now):
    labels, dist = classify(ref, now)
    cells = [dict(slot=slot, state=STATES[label], distance=round(float(dist[i, i]), 5))
             for i, (slot, label) in enumerate(zip(GRID, labels))]
    actions = []
    done = set()
    for cycle in permutation_cycles(dist, ref.occupied, now.occupied):
        for a, b in cycle_swaps(cycle):
            actions.append(f"{GRID[a]} ile {GRID[b]} parçalarının yerini değiştirin.")
        done.update(cycle)

    n = len(GRID)
    slots_idx = np.arange(n)
    use_shape = ref.ink is not None and now.ink is not None
    ref_shapes = {}
    now_shapes = {}

    def shape_of(cache, ink, slot):
        if slot not in cache:
            cache[slot] = _cell_shape(ink, slot)
        return cache[slot]

    def edge_ok(i, j, d_lim, ok_ratio, u_lim, s_lim):
        d = float(dist[i, j])
        if d > d_lim:
            return False
        # Global mutual nearest neighbor across all occupied slots (with ratio guard for single-edge moves).
        row_all = dist[i, now.occupied & (slots_idx != j)]
        col_all = dist[ref.occupied & (slots_idx != i), j]
        sec_all = min(float(row_all.min()) if row_all.size else math.inf,
                      float(col_all.min()) if col_all.size else math.inf)
        if not (ok_ratio * d < sec_all):
            return False
        # Clear margin against all remaining unresolved slots (labels != 0 and not yet resolved).
        unres_now = np.array([now.occupied[k] and labels[k] != 0 and k not in done and k != j for k in range(n)])
        unres_ref = np.array([ref.occupied[k] and labels[k] != 0 and k not in done and k != i for k in range(n)])
        row_err = dist[i, unres_now]
        col_err = dist[unres_ref, j]
        sec_err = min(float(row_err.min()) if row_err.size else math.inf,
                      float(col_err.min()) if col_err.size else math.inf)
        if not (2.0 * d + 0.03 < sec_err):
            return False
        # Candidate-only radial shape check on white-balanced 64x64 cells when available.
        if use_shape:
            uw1, srad = _shape_gap(shape_of(ref_shapes, ref.ink, i), shape_of(now_shapes, now.ink, j))
            if uw1 > u_lim or srad > s_lim:
                return False
        return True

    # Step A: Safe closed permutation cycles (k >= 2) among remaining wrong slots.
    wrong_rem = [k for k in range(n) if labels[k] == 3 and k not in done]
    if len(wrong_rem) >= 2:
        nxt = {}
        for a in wrong_rem:
            best_b = min((b for b in wrong_rem if b != a), key=lambda b: float(dist[a, b]))
            if edge_ok(a, best_b, 0.14, 1.0, 0.040, 0.030):
                nxt[a] = best_b
        visited = set()
        extra_cycles = []
        for start in sorted(nxt):
            if start in visited:
                continue
            path = []
            pos = {}
            cur = start
            while cur in nxt and cur not in visited and cur not in pos:
                pos[cur] = len(path)
                path.append(cur)
                cur = nxt[cur]
            if cur in pos:
                cyc = path[pos[cur]:]
                if len(cyc) >= 2:
                    first = min(range(len(cyc)), key=lambda idx: cyc[idx])
                    extra_cycles.append(tuple(cyc[first:] + cyc[:first]))
            visited.update(path)
        extra_cycles.sort(key=lambda cyc: cyc[0])
        for cyc in extra_cycles:
            for a, b in cycle_swaps(cyc):
                actions.append(f"{GRID[a]} ile {GRID[b]} parçalarının yerini değiştirin.")
            done.update(cyc)

    # Step B: Safe partial best-first assignment for remaining missing <- extra moves.
    miss_rem = [i for i in range(n) if labels[i] == 1 and i not in done]
    extr_rem = [j for j in range(n) if labels[j] == 2 and j not in done]
    cands = [
        (float(dist[i, j]), i, j)
        for i in miss_rem
        for j in extr_rem
        if edge_ok(i, j, 0.08, 1.5, 0.026, 0.016)
    ]
    cands.sort()
    for _, i, j in cands:
        if i in done or j in done:
            continue
        actions.append(f"{GRID[j]} parçasını {GRID[i]} gözüne taşıyın.")
        done.update((i, j))

    for i, a in enumerate(GRID):
        if labels[i] and i not in done:
            actions.append(["", f"{a} gözüne eksik parçayı ekleyin.",
                            f"{a} gözündeki fazla parçayı çıkarın.",
                            f"{a} parçasını referansla karşılaştırın."][labels[i]])
    return dict(cells=cells, actions=actions, ok=not bool(labels.any()))


def demo(scenario):
    folder = ROOT/"model"/"prova"
    if scenario not in ("ok", "missing", "extra", "swap", "wrong", "mixed"):
        raise ValueError("Bilinmeyen senaryo.")
    return tuple(read_bgr(folder/(key + ".png")) for key in ("reference", scenario))
