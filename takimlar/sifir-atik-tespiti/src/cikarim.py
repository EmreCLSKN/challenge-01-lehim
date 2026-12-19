"""Ortak çıkarım yardımcıları (degerlendir.py ve canli.py kullanır).
Bağımlılıklar: numpy, cv2, onnxruntime."""
import glob
import os
import numpy as np
import cv2

GIRDI = 320


def model_yolu_bul(model):
    """--model dosya ya da klasör olabilir; klasörde ilk .onnx aranır."""
    if os.path.isdir(model):
        adaylar = sorted(glob.glob(os.path.join(model, "*.onnx")))
        if not adaylar:
            raise FileNotFoundError(f"{model} içinde .onnx yok")
        return adaylar[0]
    return model


def oturum_ac(model, artifacts=None, tensor_bits=8):
    """Önce TIDLExecutionProvider, olmazsa CPU. Gerçek provider listesini loglar."""
    import onnxruntime as ort
    onnx_yolu = model_yolu_bul(model)
    if artifacts is None:
        taban = model if os.path.isdir(model) else os.path.dirname(os.path.abspath(model))
        artifacts = os.path.join(taban, "artifacts")
    mevcut = ort.get_available_providers()
    saglayicilar, secenekler = [], []
    artifacts_var = os.path.isdir(artifacts) and any(f.endswith(".bin") for f in os.listdir(artifacts))
    if "TIDLExecutionProvider" in mevcut and not artifacts_var:
        print(f"[UYARI] {artifacts} içinde derlenmiş TIDL dosyası yok; CPU'da çalışılacak.")
    if "TIDLExecutionProvider" in mevcut and artifacts_var:
        saglayicilar.append("TIDLExecutionProvider")
        secenekler.append({"artifacts_folder": artifacts, "tensor_bits": tensor_bits,
                           "core_start_idx": int(os.environ.get("TIDL_CORE_START_IDX", "1"))})
    else:
        print("[UYARI] TIDLExecutionProvider yok (TI edgeai onnxruntime kurulu değil?), CPU'ya düşülüyor.")
    saglayicilar.append("CPUExecutionProvider")
    secenekler.append({})
    try:
        so = ort.SessionOptions()
        sess = ort.InferenceSession(onnx_yolu, sess_options=so,
                                    providers=saglayicilar, provider_options=secenekler)
    except Exception as e:  # TIDL oturumu açılamazsa CPU yedeği
        print(f"[UYARI] TIDL oturumu açılamadı ({e}); yalnızca CPU deneniyor.")
        sess = ort.InferenceSession(onnx_yolu, providers=["CPUExecutionProvider"])
    print("[BİLGİ] Kullanılan provider'lar (session.get_providers()):", sess.get_providers())
    if sess.get_providers()[0] != "TIDLExecutionProvider":
        print("[UYARI] Çıkarım hızlandırıcıda DEĞİL, CPU'da çalışıyor.")
    return sess


def letterbox(img, boyut=GIRDI):
    h, w = img.shape[:2]
    r = min(boyut / h, boyut / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ust, sol = (boyut - nh) // 2, (boyut - nw) // 2
    tuval = np.full((boyut, boyut, 3), 114, np.uint8)
    tuval[ust:ust + nh, sol:sol + nw] = res
    return tuval, r, sol, ust


def girdi_hazirla(sess, tuval_bgr):
    """BGR uint8 -> modelin beklediği tensör. Girdi tipi float ise 0-1'e ölçekler.
    Varsayım: girdi NCHW, RGB (Ultralytics export varsayılanı)."""
    gi = sess.get_inputs()[0]
    x = cv2.cvtColor(tuval_bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
    if "uint8" in gi.type:
        return np.ascontiguousarray(x, dtype=np.uint8)
    return np.ascontiguousarray(x, dtype=np.float32) / 255.0


def nms(kutular, skorlar, esik):
    """kutular: Nx4 xyxy. İndeks listesi döner (numpy)."""
    if len(kutular) == 0:
        return []
    x1, y1, x2, y2 = kutular.T
    alan = (x2 - x1) * (y2 - y1)
    sira = skorlar.argsort()[::-1]
    sec = []
    while sira.size:
        i = sira[0]
        sec.append(i)
        xx1 = np.maximum(x1[i], x1[sira[1:]]); yy1 = np.maximum(y1[i], y1[sira[1:]])
        xx2 = np.minimum(x2[i], x2[sira[1:]]); yy2 = np.minimum(y2[i], y2[sira[1:]])
        kes = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = kes / (alan[i] + alan[sira[1:]] - kes + 1e-9)
        sira = sira[1:][iou <= esik]
    return sec


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ham_ciktilari_coz(cikti, girdi=GIRDI):
    """TIDL için kesilmiş YOLOv8 (altı ham çıktı: her ölçekte 64 kanallı kutu + nc kanallı sınıf) çıktısını
    tek (1, 4+nc, N) tensöre çevirir: DFL softmax, dist2bbox ve sigmoid CPU'da yapılır.
    Tek çıktılı (tam) model verilirse olduğu gibi döner."""
    if len(cikti) == 1:
        return cikti
    kutu = sorted((np.asarray(c, np.float32) for c in cikti if np.asarray(c).shape[1] == 64),
                  key=lambda c: -c.shape[2])
    sinif = sorted((np.asarray(c, np.float32) for c in cikti if np.asarray(c).shape[1] != 64),
                   key=lambda c: -c.shape[2])
    sonuc = []
    for reg, cls in zip(kutu, sinif):
        _, _, h, w = reg.shape
        stride = girdi / h
        r = reg[0].reshape(4, 16, h * w)
        r = np.exp(r - r.max(1, keepdims=True))
        r = r / r.sum(1, keepdims=True)
        d = (r * np.arange(16, dtype=np.float32)[None, :, None]).sum(1)  # (4, h*w): l, t, r, b
        gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        ax, ay = gx.reshape(-1), gy.reshape(-1)
        x1, y1, x2, y2 = ax - d[0], ay - d[1], ax + d[2], ay + d[3]
        kutular = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]) * stride
        sonuc.append(np.concatenate([kutular, _sigmoid(cls[0].reshape(cls.shape[1], h * w))], 0))
    return [np.concatenate(sonuc, 1)[None]]


def cozumle(cikti, r, sol, ust, orj_w, orj_h, guven=0.25, nms_esik=0.45):
    """YOLOv8 çıktısı (1, 4+nc, N) veya (1, N, 4+nc): cx,cy,w,h + sınıf skorları (objectness yok).
    Döner: (M,6) [x1,y1,x2,y2,skor,sinif] orijinal görüntü pikselinde."""
    p = np.squeeze(np.asarray(cikti[0]), 0) if np.asarray(cikti[0]).ndim == 3 else np.asarray(cikti[0])
    if p.shape[0] < p.shape[1]:
        p = p.T  # (N, 4+nc)
    p = p.astype(np.float32)
    sk = p[:, 4:]
    sinif = sk.argmax(1)
    skor = sk[np.arange(len(sk)), sinif]
    m = skor >= guven
    p, sinif, skor = p[m], sinif[m], skor[m]
    if len(p) == 0:
        return np.zeros((0, 6), np.float32)
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    kb = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    kb[:, [0, 2]] = (kb[:, [0, 2]] - sol) / r
    kb[:, [1, 3]] = (kb[:, [1, 3]] - ust) / r
    kb[:, [0, 2]] = kb[:, [0, 2]].clip(0, orj_w)
    kb[:, [1, 3]] = kb[:, [1, 3]].clip(0, orj_h)
    # sınıf-başı NMS: sınıfa göre ofset
    ofs = sinif[:, None].astype(np.float32) * 4096.0
    sec = nms(kb + ofs, skor, nms_esik)
    return np.concatenate([kb[sec], skor[sec, None], sinif[sec, None].astype(np.float32)], 1)


def tespit(sess, bgr, guven=0.25, nms_esik=0.45):
    """Tek kare uçtan uca. (tespitler, süre_ms) döner; süre ön işleme+çıkarım+son işlemi kapsar."""
    import time
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    tuval, r, sol, ust = letterbox(bgr)
    x = girdi_hazirla(sess, tuval)
    cikti = sess.run(None, {sess.get_inputs()[0].name: x})
    d = cozumle(ham_ciktilari_coz(cikti), r, sol, ust, w, h, guven, nms_esik)
    return d, (time.perf_counter() - t0) * 1000.0
