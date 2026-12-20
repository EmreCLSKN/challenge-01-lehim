// Konumlar motorda çekim anındaki kamera pozuyla ENU'ya dönüştürülmüştür.
// Kamera hareketini bir daha çıkarmıyoruz. Poz hatası olasılığını artırıyor.
(function (kok) {
  "use strict";
  const durumlar = new WeakMap();
  const tahminSuresi = 2;
  const eksen = [0, 1, 2];
  const uzaklik = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const dizi = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);

  function sifirla(iz) {
    durumlar.delete(iz);
    iz.pos = iz.v = iz.v2 = null;
    iz.hist = [];
  }

  function bilgi(iz) {
    const d = durumlar.get(iz);
    if (!d || !iz.v) {
      const sabit = !!d && d.sabit;
      return { hareketli: false, guvenilir: sabit, durum: sabit ? "duruyor" : "belirsiz",
               hiz: sabit ? 0 : null, yon: null, p2: null, sure: null };
    }
    const v = iz.v;
    return { hareketli: true, guvenilir: true, durum: "hareketli",
             hiz: Math.hypot(v[0], v[1]),
             yon: (Math.atan2(v[0], v[1]) * 180 / Math.PI + 360) % 360,
             p2: iz.pos.map((x, i) => x + tahminSuresi * v[i]), sure: tahminSuresi };
  }

  function gecerli(m, tr) {
    if (!m || !m.connected || !(m.pose_mode === "ekf" ||
        (m.pose_mode === "vo" && Number.isFinite(m.vo_inlier) && m.vo_inlier > 0))) return false;
    return dizi(m.cam_pos_enu, 3) && dizi(m.cam_R_enu, 9) &&
      tr && tr.has_depth && dizi(tr.world_enu, 3) &&
      Number.isFinite(tr.distance_m) && tr.distance_m > 0 &&
      Number.isFinite(tr.sigma_z_m) && tr.sigma_z_m >= 0 && tr.sigma_z_m <= 0.35 * tr.distance_m &&
      Number.isFinite(tr.conf_avg) && tr.conf_avg >= 3 && tr.conf_avg <= 7 &&
      Number.isFinite(tr.samples) && tr.samples >= 6;
  }

  function donus(a, b) {
    // ||R1 - R2||_F = 2 sqrt(2) sin(açı / 2). Küçük açılarda da kararlı.
    let s = 0;
    for (let i = 0; i < 9; i++) s += (a[i] - b[i]) ** 2;
    return 2 * Math.asin(Math.min(1, Math.sqrt(s / 8)));
  }

  // Ağırlıklı doğru. Zamanı son çekime göre merkezle. İlk uyumdan çok
  // sapan örneklerin ağırlığını ikinci geçişte Huber kuralıyla düşür.
  function uydur(q, ilk) {
    const t = q[q.length - 1].t;
    let sw = 0, sx = 0, sxx = 0;
    const sy = [0, 0, 0], sxy = [0, 0, 0];
    for (const a of q) {
      const x = a.t - t;
      let w = 1 / (a.e * a.e);
      if (ilk) {
        const hata = uzaklik(a.p, ilk.p.map((y, k) => y + x * ilk.v[k]));
        if (hata > 2 * a.e) w *= 2 * a.e / hata;
      }
      sw += w;
      sx += w * x;
      sxx += w * x * x;
      for (const k of eksen) {
        sy[k] += w * a.p[k];
        sxy[k] += w * x * a.p[k];
      }
    }
    const payda = sxx - sx * sx / sw;
    const v = eksen.map(k => (sxy[k] - sx * sy[k] / sw) / payda);
    const p = eksen.map(k => (sy[k] - sx * v[k]) / sw);
    // Ardışık konumlar motorda süzüldüğünden tüm örnekler bağımsız değil.
    const hataV = Math.sqrt(Math.max(1, q.length / 8) / payda);
    return { v, p, hataV };
  }

  function kestir(iz, d, dt) {
    const q = d.q, son = q[q.length - 1], t = son.t;
    const sure = t - q[0].t;
    if (q.length < 5 || sure < 0.48) {
      iz.pos = son.p;
      iz.v = null;
      d.aday = null;
      d.sabit = false;
      return;
    }
    const { v, p, hataV } = uydur(q, uydur(q));
    let pozHatasi = 0;
    for (let i = 1; i < q.length; i++) pozHatasi += q[i].pozHatasi;
    const esik = 0.20 + 2.1 * hataV + pozHatasi / sure;
    const hiz = Math.hypot(v[0], v[1]);
    // Tek basamaklı derinlik değişimini sürekli yürüyüşten ayır. Pencerenin
    // iki yarısında da aynı yönü ara. Son yarı ters dönerse eski oku kaldır.
    const orta = Math.floor(q.length / 2);
    const bas = uydur(q.slice(0, orta + 1)).v;
    const sonV = uydur(q.slice(orta)).v;
    const izd = u => (u[0] * v[0] + u[1] * v[1]) / Math.max(0.001, hiz);
    const ileri = izd(sonV);
    const tutarli = uzaklik(son.p, p) <= 0.09 + 2.5 * son.e &&
      Math.hypot(sonV[0] - v[0], sonV[1] - v[1]) <= 0.65 * hiz + esik;
    if (!iz.v) {
      if (tutarli && hiz > esik && izd(bas) > 0.25 * hiz && ileri > 0.4 * hiz) {
        if (d.aday === null) d.aday = t;
        if (t - d.aday >= 0.12) iz.v = v.slice();
      } else d.aday = null;
    } else if (!tutarli || hiz < 0.62 * esik || ileri < 0.22 * hiz) {
      // Durdurma eşiği başlatma eşiğinden düşük. Belirsiz yönde tahmin yapma.
      iz.v = null;
      d.aday = null;
    }
    d.sabit = !iz.v && esik < 1.2 && hiz < 0.62 * esik &&
      Math.hypot(sonV[0], sonV[1]) < esik && tutarli;
    if (iz.v) {
      const a = 1 - Math.exp(-dt / 0.17);
      iz.v = iz.v.map((u, k) => u + a * (v[k] - u));
      if (Math.abs(v[2]) < esik) iz.v[2] = 0;
    }
    // Dururken ölçüm gürültüsü içinde kalan işaretçiyi yerinde tut.
    iz.pos = d.sabit && uzaklik(iz.pos, p) < son.e ? iz.pos : p;
  }

  function guncelle(iz, st, tr) {
    const m = st.mavlink, t = st.capture_s;
    if (!Number.isFinite(t) || !gecerli(m, tr)) return sifirla(iz);
    let d = durumlar.get(iz);
    if (!d || d.id !== tr.id || d.mod !== m.pose_mode || d.epoch !== st.reset_epoch ||
        t < d.son.t || t - d.son.t > 0.45) {
      sifirla(iz);
      d = { id: tr.id, mod: m.pose_mode, epoch: st.reset_epoch, q: [],
            son: null, aday: null, sabit: false };
      durumlar.set(iz, d);
    }
    const once = d.son;
    if (once && t === once.t) return;
    const dt = once ? t - once.t : 0;
    const z = tr.distance_m, p = tr.world_enu.slice();
    // sigma_z kutu içindeki yayılım. Komşu pikseller bağımlı olduğundan
    // belirsizliği doğrudan örnek sayısının kareköküne bölme.
    const e = (0.018 + 0.005 * z + 0.13 * tr.sigma_z_m) *
      Math.sqrt(1 + 18 / tr.samples + (7 - tr.conf_avg) / 4);
    const c = m.cam_pos_enu.slice(), r = m.cam_R_enu.slice();
    let pozHatasi = 0;
    if (once) {
      const adim = uzaklik(c, once.c);
      const aci = donus(r, once.r);
      const tarama = adim + aci * Math.max(z, once.z);
      const sinir = 0.14 + 4.5 * dt + 2.2 * Math.max(e, once.e);
      if (adim > 0.15 + 6 * dt || aci > 0.05 + 2.2 * dt ||
          uzaklik(p, once.p) > sinir || Math.abs(z - once.z) > sinir + tarama) {
        return sifirla(iz);
      }
      pozHatasi = tarama * (m.pose_mode === "vo" ? 0.13 + 2.4 / m.vo_inlier : 0.12);
    }
    d.son = { t, c, r, z, p, e, pozHatasi };
    d.q.push(d.son);
    while (t - d.q[0].t > 1.0) d.q.shift();
    kestir(iz, d, dt);
    iz.hist.push({ t, p: iz.pos });
    while (t - iz.hist[0].t > 4 || iz.hist.length > 160) iz.hist.shift();
  }

  kok.MerlinHareket = { guncelle, sifirla, bilgi };
})(typeof window === "undefined" ? globalThis : window);
