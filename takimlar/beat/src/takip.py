# dosya: takip.py — v4 (kenarda kesik görünen nesnenin kutusu kadraja girdikçe büyür): iki SAM3 sonucu arasında kutuları taşıyan hafif takipçi (yalnız OpenCV + numpy)
#
# SAM3'ün sonucu birkaç saniye ESKİ bir kareye aittir. Bu yüzden son karelerin küçük gri kopyaları saklanır; sonuç gelince kutular
# o kareden bugüne hızlıca ilerletilir (yetiştirme), sonra her yeni karede taşınmaya devam eder.
# Öncü noktalar: SAM3 bir kareyi alınca (mark) o kareden görüntünün her yerine dağılmış noktalar seçilir ve her karede izlerle AYNI akış
# çağrısında taşınır. Sonuç geldiğinde kutunun içindeki öncüler zaten bugündedir: kareleri baştan yürütmek (0,3-0,7 sn) gerekmez.
# Yöntem: kutunun içindeki köşe noktaları optik akışla izlenir; kutu, noktaların ortanca kayması ve ortanca ölçek değişimi kadar oynar.
import collections

import cv2
import numpy as np

# ==== AYARLAR (buradan değiştir) ====
WIDTH = 320                 # izlemenin yapıldığı gri görüntünün genişliği (320, 480 ve 640 aynı doğruluğu verdi)
SKIP_AFTER = 60             # yetiştirirken bundan çok kare gerideyse her ikinci kare atlanır (4 iken hızlı araçlar kaçıyordu)
POINTS = 24                 # kutu başına en çok nokta
MIN_POINTS = 5              # bundan az nokta kalırsa kutu kendi son hızıyla gider
MAX_LOST = 4                # art arda bu kadar kare izlenemeyen kutu silinir
MATCH_IOU = 0.3             # yeni sonuçla eski iz bu kadar örtüşürse aynı nesne sayılır (numarası korunur)
EDGE, GROW = 0.012, 1.6      # kutunun kenarı görüntü kenarına bu kadar yakınsa nesne kesiktir; kadraja girdikçe kutusu en çok bu kat büyür
PROBES = 220                # öncü nokta sayısı (0: kapalı)
FLOW = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03))


def overlap(first, second):
    width, height = min(first[2], second[2]) - max(first[0], second[0]), min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / ((first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - width * height)


class Track:
    """Kutu küçük görüntünün pikselindedir."""

    def __init__(self, label, score, box, number):
        self.label, self.score, self.box, self.number = label, score, np.array(box, np.float32), number
        self.points, self.speed, self.lost = np.zeros((0, 1, 2), np.float32), np.zeros(2, np.float32), 0
        self.cut = np.zeros(4, bool)                         # SAM3 bulduğunda hangi kenarı görüntü kenarında kesikti (sol, üst, sağ, alt)

    def visible(self, width, height):
        """Ekranda gösterilecek kutu: görüntüye kırpılır; kesik nesne içeri doğru kaydıysa o kenar, görüntü kenarında tutulur. Takibin kendi
        kutusu değişmez."""
        box = self.box.copy()
        for side, edge in enumerate((0, 0, width, height)):
            axis, inward = side % 2, 1 if side < 2 else -1
            if self.cut[side] and (box[side] - edge) * inward > 0:
                other, longest = box[(side + 2) % 4], (box[axis + 2] - box[axis]) * GROW
                box[side] = max(edge, other - longest) if side < 2 else min(edge, other + longest)
        return np.clip(box, 0, (width, height, width, height))

    def seed(self, gray):
        """Kutunun ortasından (kenarlarda arka plan vardır) izlenebilir noktalar seçer."""
        height, width = gray.shape
        margin_x, margin_y = (self.box[2] - self.box[0]) * 0.15, (self.box[3] - self.box[1]) * 0.12
        x1, y1 = max(0, int(self.box[0] + margin_x)), max(0, int(self.box[1] + margin_y))
        x2, y2 = min(width, int(self.box[2] - margin_x) + 1), min(height, int(self.box[3] - margin_y) + 1)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        found = cv2.goodFeaturesToTrack(gray[y1:y2, x1:x2], POINTS, 0.01, max(2, int(min(x2 - x1, y2 - y1) / 8)))
        if found is not None:
            self.points = found.astype(np.float32) + np.array([x1, y1], np.float32)


class Tracker:
    def __init__(self):
        self.tracks, self.history, self.next_number, self.scale = [], collections.deque(), 1, 1.0
        # Öncü takımları, SAM3'ün aldığı her kare için bir tane: (başlangıç anı, ilk yerleri, şimdiki yerleri, şimdiki an). Sonuç gelirken SAM3
        # yeni kareyi çoktan almış olur: bu yüzden iki takım birlikte yaşar, işi biten bırakılır. Demet hep bütün olarak değiştirilir (iş parçacıkları)
        self.marked, self.probes, self.finished, self.counts = None, (), -1.0, [0, 0]      # counts: öncüyle / yürütülerek yerleşen kutular

    def shrink(self, frame):
        self.scale = WIDTH / frame.shape[1]
        small = cv2.resize(frame, (WIDTH, round(frame.shape[0] * self.scale)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def update(self, gray, moment, keep_from):
        """Yeni kare: izleri taşır. keep_from: bu andan eski kareler artık gerekmez (SAM3'ün işlediği karenin anı)."""
        if self.history:
            probes = tuple(probe for probe in self.probes + self.start_probe() if probe[0] > self.finished)[-3:]
            self.tracks, moved, good = advance(self.tracks, self.history[-1][1], gray, np.concatenate([probe[2] for probe in probes]) if probes else None)
            ends = np.cumsum([0] + [len(probe[2]) for probe in probes])
            self.probes = tuple((probe[0], probe[1][good[a:b]], moved[a:b][good[a:b]], moment) for probe, a, b in zip(probes, ends, ends[1:]))
        self.history.append((moment, gray))
        while len(self.history) > 1 and self.history[1][0] <= keep_from:
            self.history.popleft()

    def mark(self, moment):
        """SAM3 bu andaki kareyi aldı: öncü noktalar o kareden başlatılır (bir sonraki update'te)."""
        self.marked = moment

    def start_probe(self):
        marked, self.marked = self.marked, None
        frames = [item for item in self.history if marked is not None and item[0] >= marked - 1e-6]
        if not PROBES or not frames or abs(frames[0][0] - marked) > 1e-6:
            return ()
        height, width = frames[0][1].shape
        points = cv2.goodFeaturesToTrack(frames[0][1], PROBES, 0.004, max(4, int((width * height / PROBES) ** 0.5 * 0.55)))
        if points is None:
            return ()
        start = points = points.astype(np.float32)
        for (_, before), (_, after) in zip(frames, frames[1:]):      # işaret geç geldiyse aradaki bir-iki kare
            _, points, good = advance([], before, after, points)
            start, points = start[good], points[good]
        return ((marked, start, points, frames[-1][0]),)

    def place(self, track, probe):
        """Kutuyu içindeki öncü noktalarla bugüne taşır; yeterli nokta yoksa False."""
        margin = (track.box[2:] - track.box[:2]) * np.array([0.12, 0.10], np.float32)
        start, now = probe[1][:, 0], probe[2][:, 0]
        inside = ((start > track.box[:2] + margin) & (start < track.box[2:] - margin)).all(1)
        if inside.sum() < MIN_POINTS:
            return False
        shift, ratio, near = movement(start[inside], now[inside], (0.4, 2.5))
        if near.sum() < MIN_POINTS:
            return False
        center, half = (track.box[:2] + track.box[2:]) / 2 + shift, (track.box[2:] - track.box[:2]) / 2 * ratio
        track.box, track.points = np.concatenate([center - half, center + half]).astype(np.float32), now[inside][near][:, None].astype(np.float32)
        return True

    def catch_up(self, found, moment):
        """Yavaş kısım, başka iş parçacığında çalışabilir: SAM3'ün eski kareye ait kutularını eldeki son kareye kadar ilerletir.
        found: [(sınıf, skor, x1, y1, x2, y2)] asıl görüntü pikselinde. Döner: (izler, hangi ana kadar ilerletildi)"""
        frames = [item for item in list(self.history) if item[0] >= moment - 1e-6]
        fresh = [Track(label, score, np.array(box, np.float32) * self.scale, 0) for label, score, *box in found]
        if not frames:
            return fresh, moment
        height, width = frames[0][1].shape
        for track in fresh:
            track.cut = np.abs(track.box - (0, 0, width, height)) < np.array([width, height, width, height]) * EDGE
        probe = next((item for item in self.probes if abs(item[0] - moment) < 1e-6), None)
        ready = [track for track in fresh if probe and self.place(track, probe)]
        self.finished = moment                               # bu takım bir sonraki update'te bırakılır
        waiting = [track for track in fresh if not any(track is other for other in ready)]
        self.counts = [self.counts[0] + len(ready), self.counts[1] + len(waiting)]
        if not waiting:
            return ready, probe[3] if ready else moment
        for track in waiting:                                # öncüsü az olan (küçük ya da düz renkli) kutular eski yolla yürütülür
            track.seed(frames[0][1])
        waiting, since = self.walk(waiting, frames[0][0])
        if ready:
            ready, since_ready = self.walk(ready, probe[3])
            if since_ready != since:                         # bu arada yeni kare geldiyse ikisi aynı ana getirilir
                waiting, since = self.walk(waiting, since)
                ready, since = self.walk(ready, since_ready)[0], since
        return ready + waiting, since

    def walk(self, tracks, since):
        """İzleri since anındaki kareden eldeki son kareye taşır. Bu sırada yeni kare gelirse ona da yetişir."""
        while True:
            frames = [item for item in list(self.history) if item[0] >= since - 1e-6]
            if len(frames) < 2:
                return tracks, since
            if len(frames) > SKIP_AFTER:
                frames = frames[:-1:2] + frames[-1:]
            for (_, before), (since, after) in zip(frames, frames[1:]):
                tracks = advance(tracks, before, after)[0]

    def merge(self, fresh, since):
        """Hızlı kısım, update ile aynı iş parçacığında: yeni izler eskilerin yerine geçer, aynı nesnenin numarası korunur."""
        fresh, _ = self.walk(fresh, since)
        pairs = sorted(((overlap(new.box, old.box), a, b) for a, new in enumerate(fresh) for b, old in enumerate(self.tracks) if new.label == old.label), reverse=True)
        used_new, used_old = set(), set()
        for value, a, b in pairs:
            if value >= MATCH_IOU and a not in used_new and b not in used_old:
                used_new.add(a), used_old.add(b)
                fresh[a].number = self.tracks[b].number
        for track in fresh:
            if not track.number:
                track.number, self.next_number = self.next_number, self.next_number + 1
        self.tracks = fresh                                  # SAM3'ün görmediği izler bırakılır: son söz onundur

    def boxes(self):
        """[(numara, sınıf, skor, x1, y1, x2, y2)] asıl görüntü pikselinde"""
        if not self.history:
            return []
        height, width = self.history[-1][1].shape
        return [(track.number, track.label, track.score, *(track.visible(width, height) / self.scale)) for track in self.tracks]


def movement(old, new, limits):
    """Nokta kümesinin ortanca kayması ve ölçek değişimi; near: ortak harekete uyan noktalar (arka plan ayıklanır)"""
    shift = np.median(new - old, 0)
    near = np.abs(new - old - shift).max(1) < 3 + 0.5 * np.abs(shift).max()
    if near.sum() < MIN_POINTS:
        return shift, 1.0, near
    old, new = old[near], new[near]
    shift, ratio = np.median(new - old, 0), 1.0
    spread_old, spread_new = np.abs(old - np.median(old, 0)).sum(1), np.abs(new - np.median(new, 0)).sum(1)
    wide = spread_old > 2
    if wide.sum() >= MIN_POINTS:
        ratio = float(np.clip(np.median(spread_new[wide] / spread_old[wide]), *limits))
    return shift, ratio, near


def advance(tracks, before, after, extra=None):
    """Bütün izleri ve öncü noktaları (extra) bir kare ileri taşır; hepsi tek optik akış çağrısında.
    Döner: (kalan izler, öncülerin yeni yeri, hangi öncüler sağlam)"""
    counts = [len(track.points) for track in tracks]
    groups = [track.points for track in tracks] + ([extra] if extra is not None and len(extra) else [])
    probes, good_probes = np.zeros((0, 1, 2), np.float32), np.zeros(0, bool)
    if sum(len(group) for group in groups):
        points = np.concatenate(groups)
        moved, good, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **FLOW)
        back, good_back, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **FLOW)
        good = (good.ravel() == 1) & (good_back.ravel() == 1) & (np.abs(back - points).max((1, 2)) < 1.0)   # geri dönünce aynı yere gelmeli
        probes, good_probes = moved[sum(counts):], good[sum(counts):]
    kept, start, (height, width) = [], 0, after.shape
    for track, count in zip(tracks, counts):
        part = slice(start, start + count)
        start += count
        old, new = (points[part][good[part]][:, 0], moved[part][good[part]][:, 0]) if count else (np.zeros((0, 2)), np.zeros((0, 2)))
        near = np.zeros(0, bool)
        if len(old) >= MIN_POINTS:
            shift, ratio, near = movement(old, new, (0.9, 1.1))
        if near.sum() >= MIN_POINTS:
            track.speed, track.lost, track.points = 0.6 * track.speed + 0.4 * shift, 0, new[near][:, None].astype(np.float32)
        else:
            shift, ratio, track.lost, track.points = track.speed, 1.0, track.lost + 1, np.zeros((0, 1, 2), np.float32)
        center, half = (track.box[:2] + track.box[2:]) / 2 + shift, (track.box[2:] - track.box[:2]) / 2 * ratio
        track.box = np.concatenate([center - half, center + half]).astype(np.float32)
        inside = 0 < center[0] < width and 0 < center[1] < height
        if track.lost > MAX_LOST or not inside:
            continue
        if len(track.points) < POINTS // 2:
            track.seed(after)
        kept.append(track)
    return kept, probes, good_probes
