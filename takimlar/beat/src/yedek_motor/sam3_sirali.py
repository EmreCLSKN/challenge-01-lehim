#!/usr/bin/env python3
# dosya: sam3_sirali.py — yedek motor (parçaları her karede sırayla yükler; nedeni model_yukle.py'de): Parçalar ONNX Runtime yerine c7x_zincir.so ile çalışır
#
# sam3_canli.py bunu kullanır. Tek başına: hız ve tespit denemesi
#   (kartta: sudo su; source /opt/t3-edgeai-env)   python3 sam3_hizli.py canli/336x336 foto.jpg [tekrar]
import ctypes
import json
import multiprocessing
import os
import signal
import sys
import time

import cv2
import numpy as np

# ==== AYARLAR (buradan değiştir) ====
TIMEOUT = 20.0                # saniye: C7x bu sürede yanıt vermezse kilitlenmiş sayılır
NMS_IOU = 0.6
HERE = os.path.dirname(os.path.abspath(__file__))


class Chain:
    """Parçaları sıraya dizer ve girdi/çıktı adreslerini bağlar. C7x ile ortak bellek kullanılır: katmanlar arasında kopya yok."""

    def __init__(self, folder):
        with open(os.path.join(folder, "zincir_yedek.json"), encoding="utf-8") as file:
            self.info = json.load(file)
        self.lib = library = ctypes.CDLL(os.path.join(HERE, "c7x_zincir.so"))
        library.zincir_bellek.restype, library.zincir_bellek.argtypes = ctypes.c_void_p, [ctypes.c_long]
        library.zincir_sirala.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        library.zincir_kosu.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_long]
        library.zincir_ara.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p)]
        library.zincir_basla.argtypes = library.zincir_calistir.argtypes = [ctypes.c_double]
        if library.zincir_ac():
            raise SystemExit("C7x bağlantısı açılamadı: 'sudo su' ve 'source /opt/t3-edgeai-env' yapıldı mı?")
        rows, columns = self.info["izgara"]
        tokens = self.tokens = rows * columns
        windows = tokens // 576
        self.patches = self.share((windows, 588, 24, 24))
        stream = [self.share((1, tokens, 1024)) for _ in range(2)]
        detr, middle, flat = [self.share((2, tokens, 256)) for _ in range(2)], self.share((1, tokens, 256)), self.share((1, tokens, 256))
        # Sorgu çözücü: 120 sorgu + varlık belirteci. "ciftler": sorgular ve konumları alt alta; "cikti": sorgular + kutu düzeltmesi
        fixed = {key: self.share_copy(np.ascontiguousarray(value.astype(np.float32))) for key, value in np.load(os.path.join(folder, "cozucu_sabit.npz")).items() if not key.startswith("son_")}
        queries = len(fixed["kutu"])
        states, code, pairs = self.share((2, queries + 1, 256)), self.share((2, queries + 1, 512)), [self.share((2, 2 * queries + 2, 256)) for _ in range(2)]
        slopes, self.output = self.share((2, 8, tokens, queries + 1)), self.share((2, queries + 1, 260))
        boxes, first = [self.share((2, queries, 4)) for _ in range(2)], True
        boxes[0][:] = fixed["kutu"]
        initial, box_turn, ones = self.share_copy(boxes[0]), 0, self.share((1, 8, 32, min(576, tokens // 2)))
        ones[:] = 1
        self.names, side, turn = [], 0, 0
        for step in self.info["adimlar"]:
            name, kind = step["ad"], step["tur"]
            core = step.get("cekirdek", len(self.names) % 2)
            if kind == "coz_ara":                             # ARM: kutuları günceller, sonraki katmanın sinüs kodunu ve eğimini hazırlar
                last = step is self.info["adimlar"][-1]
                arrays = [fixed[key] for key in ("yer_y", "yer_x", "y1_agirlik", "y1_sapma", "y2_agirlik", "y2_sapma", "x1_agirlik", "x1_sapma", "x2_agirlik", "x2_sapma")]
                arrays += [self.output, initial if first else boxes[box_turn], boxes[box_turn ^ 1]] + [None if last else array for array in (states, code, slopes)]
                sizes = (ctypes.c_int * 6)(2, queries, rows, columns, fixed["y1_agirlik"].shape[0], 8)
                if library.zincir_ara(core, sizes, (ctypes.c_void_p * 16)(*[None if array is None else array.ctypes.data for array in arrays])) < 0:
                    raise SystemExit("çözücünün ara hesabı kurulamadı")
                self.names.append(name)
                first, box_turn = False, box_turn ^ 1
                continue
            base = os.path.join(os.path.dirname(os.path.abspath(folder)), "ortak") if step["ortak_klasor"] else folder
            index = library.zincir_adim(os.path.join(base, name).encode(), core, 2 if step.get("yer_tutucu") else int(step.get("kalici", False)))
            if index < 0:
                raise SystemExit(f"{base}/{name} okunamadı")
            self.names.append(name)
            constants = {}
            if kind in ("genel", "detr_oz", "detr_capraz", "coz_metin"):
                stored = np.load(os.path.join(folder, name + ("_konum" if kind == "genel" else "_sabit") + ".npz"))
                # Genel katmanın tabloları yalnız dilim dilim paylaşılır: bütünü de paylaşmak 512 MB'lık ortak belleği taşırıyordu
                constants = {key: stored[key] if kind == "genel" else self.share_copy(stored[key]) for key in stored.files}
            piece = lambda array, place: array[:, place * 576:(place + 1) * 576]
            if kind == "bas":
                for place in range(windows):
                    self.run(index, {"girdi": self.patches[place:place + 1]}, piece(stream[side], place))
            elif kind == "pencereli":
                for place in range(windows):
                    self.run(index, {"girdi": piece(stream[side], place)}, piece(stream[side ^ 1], place))
                side ^= 1
            elif kind == "genel":                             # bütün görüntüye bakar; sorgular derlendiği boyda (288) dilimlerle
                size, heads_ones = self.info["sorgu"], self.share((1, 16, 64, 576))
                heads_ones[:] = 1
                for start in range(0, tokens, size):
                    self.run(index, {"sorgu": stream[side][:, start:start + size], "girdi": stream[side],
                                     **{key: self.share_copy(np.ascontiguousarray(constants[key][..., start:start + size])) for key in ("kosinus", "sinus")}, "bir": heads_ones}, stream[side ^ 1][:, start:start + size])
                side ^= 1
            elif kind == "son":                               # çıktı pencere sırasındadır; çözücü satır sırası ister
                self.run(index, {"girdi": stream[side]}, flat)
                order = np.arange(tokens, dtype=np.int32).reshape(rows // 24, columns // 24, 24, 24).transpose(0, 2, 1, 3).ravel().astype(np.int32)
                library.zincir_sirala(core, tokens, 1024, np.ascontiguousarray(order).ctypes.data, flat.ctypes.data, detr[0].ctypes.data)
                self.names.append("sira")
            elif kind == "detr_oz":
                for prompt in range(1 if step.get("istem_ortak") else 2):      # ilk öz dikkat metinden önce: iki istem için aynı
                    source, result = detr[turn][prompt:prompt + 1], middle if step.get("istem_ortak") else detr[turn ^ 1][prompt:prompt + 1]
                    for place in range(windows):
                        self.run(index, {"sorgu": piece(source, place), "girdi": source, "konum": piece(constants["konum"], place)}, piece(result, place))
                after_shared = step.get("istem_ortak")
                turn ^= 0 if after_shared else 1
            elif kind == "coz_oz":
                for prompt in range(2):
                    self.run(index, {"girdi": states[prompt:prompt + 1], "kod": code[prompt:prompt + 1]}, pairs[0][prompt:prompt + 1])
            elif kind == "coz_metin":
                for prompt in range(2):
                    self.run(index, {"girdi": pairs[0][prompt:prompt + 1], "metin_k": constants["metin_k"][prompt:prompt + 1], "metin_v": constants["metin_v"][prompt:prompt + 1]}, pairs[1][prompt:prompt + 1])
            elif kind == "coz_goruntu":                       # ilk katmanın sorguları ve eğimi görüntüye bağlı değil: hazır sabitler
                for prompt in range(2):
                    self.run(index, {"girdi": (fixed["sorgu"] if first else pairs[1])[prompt:prompt + 1], "goruntu": detr[turn][prompt:prompt + 1],
                                     "egim": fixed["egim"] if first else slopes[prompt:prompt + 1], "bir": ones}, self.output[prompt:prompt + 1])
            else:
                for prompt in range(2):
                    source = middle if after_shared else detr[turn][prompt:prompt + 1]
                    for place in range(windows):
                        self.run(index, {"girdi": piece(source, place), "metin_k": constants["metin_k"][prompt:prompt + 1], "metin_v": constants["metin_v"][prompt:prompt + 1]},
                                 piece(detr[turn ^ 1][prompt:prompt + 1], place))
                after_shared = False
                turn ^= 1
        self.boxes = boxes[box_turn]

    def share(self, shape):
        address = self.lib.zincir_bellek(int(np.prod(shape)) * 4)
        if not address:
            raise SystemExit("C7x ile ortak bellek ayrılamadı")
        return np.ctypeslib.as_array(ctypes.cast(address, ctypes.POINTER(ctypes.c_float)), tuple(shape))

    def share_copy(self, value):
        shared = self.share(value.shape)
        shared[:] = value
        return shared

    def run(self, index, inputs, output):
        for array in [*inputs.values(), output]:
            assert array.flags["C_CONTIGUOUS"] and array.dtype == np.float32
        names = (ctypes.c_char_p * len(inputs))(*[name.encode() for name in inputs])
        addresses = (ctypes.c_void_p * len(inputs))(*[array.ctypes.data for array in inputs.values()])
        if self.lib.zincir_kosu(index, len(inputs), names, addresses, output.ctypes.data, output.nbytes):
            raise SystemExit("bir adımda çok fazla dilim")

    def start(self):
        self.check(self.lib.zincir_basla(60.0))

    def process(self):
        self.check(self.lib.zincir_calistir(TIMEOUT))

    def check(self, status):
        if status:
            what = "yanıt vermiyor" if status < 0 else f"{self.names[status % 100]} parçası {'yüklenemedi' if status < 200 else 'çalışmadı'}"
            raise RuntimeError(f"C7x: {what} (kod {status}). Kartı yeniden başlatıp deneyin.")

    def times(self):
        """[(ad, hesap ms, yükleme ms, bekleme ms)]"""
        rows = []
        for index, name in enumerate(self.names):
            values = [ctypes.c_double() for _ in range(3)]
            self.lib.zincir_sure(index, *[ctypes.byref(value) for value in values])
            rows.append((name, *[value.value for value in values]))
        return rows


def to_patches(image, info):
    """BGR görüntü -> [pencere,588,24,24] (SAM3 ön işlemesi: en boy oranına bakmadan esnetme, RGB, -1..1)"""
    size, (rows, columns) = (info["genislik"], info["yukseklik"]), info["izgara"]
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA if size[0] < image.shape[1] else cv2.INTER_LINEAR)
    pixels = resized[:, :, ::-1].astype(np.float32) / np.float32(127.5) - np.float32(1.0)
    return pixels.reshape(rows // 24, 24, 14, columns // 24, 24, 14, 3).transpose(0, 3, 6, 2, 5, 1, 4).reshape(-1, 588, 24, 24)


def c7x_process(folder, blocks, pipe):
    """C7x süreci. Ana programla boruyla konuşur: ana program ölürse boru kapanır (EOFError) ve burası parçaları bırakıp çıkar; yüklü
    parçayla ölmek C7x'i kilitler. multiprocessing.Event kullanılmadı: ana program beklerken öldürülünce bu süreç sonsuza dek asılı kalıyordu."""
    signal.signal(signal.SIGINT, signal.SIG_IGN), signal.signal(signal.SIGTERM, signal.SIG_IGN)      # kapanışı ana program yönetir
    os.setpriority(os.PRIO_PROCESS, 0, -10)                   # ARM'daki işi kısa ama C7x onu bekliyor: önce o çalışsın
    chain = None
    try:
        chain = Chain(folder)
        chain.start()
        patches, output, boxes = (np.frombuffer(block, np.float32).reshape(array.shape) for block, array in zip(blocks, (chain.patches, chain.output, chain.boxes)))
        pipe.send(("hazir", 0.0))
        while pipe.recv() == "kare":
            chain.patches[:] = patches
            began = time.perf_counter()
            chain.process()
            seconds = time.perf_counter() - began
            output[:], boxes[:] = chain.output, chain.boxes
            if os.environ.get("SAM3_IZLE"):
                for row in chain.times():
                    print("%-5s hesap %6.1f  yukleme %6.1f  bekleme %6.1f" % row, file=sys.stderr, flush=True)
            pipe.send(("bitti", seconds))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass                                                  # ana program kapandı ya da öldürüldü
    except (RuntimeError, SystemExit) as error:
        try:
            pipe.send(("hata", str(error)))
        except OSError:
            pass
        os._exit(1)                                           # C7x yanıt vermiyor ya da bellek dolu: düzgün kapatma da asılı kalabilir
    finally:
        if chain is not None:
            if os.environ.get("SAM3_IZLE") and "c7x_havuz" in os.environ.get("LD_PRELOAD", ""):
                pool = ctypes.CDLL(os.path.join(HERE, "c7x_havuz.so"))
                print(f"havuz: {pool.havuz_sayisi()} ag, {pool.havuz_mb()} MB, beklenmedik degisen {pool.havuz_denetle()}", file=sys.stderr, flush=True)
            chain.lib.zincir_kapat()


class FastSam3:
    """detect(): görüntü -> tespitler. C7x işi ayrı süreçtedir; ARM'da yalnız ön işleme ve son skor hesabı (birkaç ms) kalır."""

    def __init__(self, folder):
        if not os.path.isfile(os.path.join(folder, "zincir_yedek.json")):
            raise SystemExit(f"{folder} içinde model yok.")
        with open(os.path.join(folder, "zincir_yedek.json"), encoding="utf-8") as file:
            self.info = json.load(file)
        fixed = np.load(os.path.join(folder, "cozucu_sabit.npz"))
        self.finals = {key[4:]: fixed[key] for key in fixed.files if key.startswith("son_")}
        context, tokens, queries = multiprocessing.get_context("spawn"), self.info["izgara"][0] * self.info["izgara"][1], len(fixed["kutu"])
        blocks = [context.RawArray("f", tokens * 588), context.RawArray("f", 2 * (queries + 1) * 260), context.RawArray("f", 2 * queries * 4)]
        self.patches, self.output, self.boxes = (np.frombuffer(block, np.float32).reshape(shape) for block, shape in zip(blocks, ((-1, 588, 24, 24), (2, queries + 1, 260), (2, queries, 4))))
        self.pipe, other = context.Pipe()
        self.seconds = 0.0                                    # son karenin C7x süresi
        self.process = context.Process(target=c7x_process, args=(os.path.abspath(folder), blocks, other))
        # Havuz yalnız C7x sürecine yüklenir (nedeni c7x_havuz.c'de); yoksa her şey çalışır, yalnız daha yavaş
        pool, before = os.path.join(HERE, "c7x_havuz.so"), os.environ.get("LD_PRELOAD")
        if os.path.isfile(pool) and not os.environ.get("SAM3_HAVUZSUZ"):
            os.environ["LD_PRELOAD"] = pool
        self.process.start()
        os.environ.pop("LD_PRELOAD", None) if before is None else os.environ.update(LD_PRELOAD=before)
        other.close()
        try:
            self.wait()
        except BaseException:                                 # yüklerken Ctrl+C ya da hata: C7x süreci asılı kalmasın
            self.close()
            raise

    def wait(self):
        """C7x sürecinden iletiyi bekler; süreç ölürse ya da hata bildirirse anlaşılır hatayla durur."""
        try:
            while not self.pipe.poll(0.5):
                if not self.process.is_alive():
                    raise EOFError
            kind, value = self.pipe.recv()
        except (EOFError, ConnectionResetError):
            raise RuntimeError(f"C7x süreci kapandı (çıkış kodu {self.process.exitcode}). Kartı yeniden başlatıp deneyin.") from None
        if kind == "hata":
            raise RuntimeError(value)
        self.seconds = value

    def detect(self, image, shape=None, threshold=None):
        """-> [(sınıf, skor, x1, y1, x2, y2)]; kutular shape (yükseklik, genişlik) pikselinde, verilmezse görüntünün kendi pikselinde"""
        shape = shape or image.shape
        self.patches[:] = to_patches(image, self.info)
        self.pipe.send("kare")
        self.wait()
        scores = final_scores(self.output[:, :, :256], self.finals)
        corners = np.concatenate([self.boxes[..., :2] - self.boxes[..., 2:] / 2, self.boxes[..., :2] + self.boxes[..., 2:] / 2], -1)
        boxes = np.clip(corners - np.array(self.info["kutu_payi"], np.float32), 0, 1) * np.array([shape[1], shape[0]] * 2, np.float32)
        found = []
        for label in range(len(scores)):
            chosen = scores[label] > (self.info["esik"] if threshold is None else threshold)
            for row in suppress(np.column_stack([scores[label][chosen], boxes[label][chosen]])):
                found.append((label, *[float(value) for value in row]))
        return found

    def close(self):
        """C7x parçalarını düzgün bıraktırır. Birden çok kez çağrılabilir. Borunun kapanması tek başına yeter: karşı taraf bunu görünce çıkar."""
        self.pipe.close()
        self.process.join(30)


def final_scores(states, constants):
    """Son katmanın sorguları [2,1+Q,256] -> skor [2,Q] (0: insan, 1: araç). Her sorgunun metinle benzerliği x "bu sınıf görüntüde var mı" olasılığı"""
    normal = lambda x: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    queries = normal(states[:, 1:]) * constants["kazanc"] + constants["kayma"]
    logits = np.clip(np.einsum("pqd,pd->pq", queries, constants["yon"]) + constants["pay"][:, None], -12, 12)
    token = normal(states[:, 0]) * constants["varlik_kazanc"] + constants["varlik_kayma"]
    for number in range(3):
        token = token @ constants[f"varlik{number}_agirlik"].T + constants[f"varlik{number}_sapma"]
        token = np.maximum(token, 0) if number < 2 else np.clip(token, -10, 10)
    return 1 / (1 + np.exp(-logits)) / (1 + np.exp(-token))


def suppress(rows):
    """Aynı nesneye iki kutu: güvenlisi kalır."""
    keep = []
    for row in rows[np.argsort(-rows[:, 0])]:
        for other in keep:
            width, height = min(row[3], other[3]) - max(row[1], other[1]), min(row[4], other[4]) - max(row[2], other[2])
            if width > 0 and height > 0 and width * height / ((row[3] - row[1]) * (row[4] - row[2]) + (other[3] - other[1]) * (other[4] - other[2]) - width * height) > NMS_IOU:
                break
        else:
            keep.append(row)
    return keep


if __name__ == "__main__":
    picture, began = cv2.imread(sys.argv[2]), time.perf_counter()
    model = FastSam3(sys.argv[1])
    print(f"model yüklendi: {time.perf_counter() - began:.1f} sn", flush=True)
    try:
        for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3):
            began = time.perf_counter()
            objects = model.detect(picture)
            print(f"C7x {model.seconds:.3f}, toplam {time.perf_counter() - began:.3f} sn | " + ", ".join(f"{model.info['siniflar'][o[0]]} {o[1]:.2f}" for o in objects[:8]), flush=True)
        for item in objects:
            print(model.info["siniflar"][item[0]], [round(value, 2) for value in item[1:]])
    finally:
        model.close()
