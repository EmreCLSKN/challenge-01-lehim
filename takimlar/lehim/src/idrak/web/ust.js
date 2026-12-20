// İDRAK üstten görünüm. Kaynak Three.js tamponlarında (D, Y, -K), diğer tüm
// konumlar metrik ENU. Dünya eksenleri dron döndüğünde dönmez.
(function () {
  "use strict";

  const camgobegi = "#67e8f9", sari = "#fcd36a", beyaz = "#e8f2ff";
  const yazi = "600 11px system-ui, sans-serif", sayi = "11px ui-monospace, monospace";
  const sinirla = (x, a, b) => Math.max(a, Math.min(b, x));
  const ondalik = x => x.toFixed(1).replace(".", ",");
  const gecerli = p => p && Number.isFinite(p[0]) && Number.isFinite(p[1]);

  function cizgi(c, noktalar, renk, kalinlik = 1) {
    c.beginPath();
    for (const [x, y] of noktalar) c.lineTo(x, y);
    c.lineWidth = kalinlik;
    c.strokeStyle = renk;
    c.stroke();
  }

  function daire(c, x, y, r, dolgu, kenar, kalinlik = 1) {
    c.beginPath();
    c.arc(x, y, r, 0, Math.PI * 2);
    if (dolgu) { c.fillStyle = dolgu; c.fill(); }
    if (kenar) { c.lineWidth = kalinlik; c.strokeStyle = kenar; c.stroke(); }
  }

  function kart(c, x, y, w, h, kenar = "#2c455e") {
    c.beginPath();
    if (c.roundRect) c.roundRect(x, y, w, h, 6);
    else c.rect(x, y, w, h);
    c.fillStyle = "rgba(9, 20, 34, .94)";
    c.fill();
    c.lineWidth = 1;
    c.strokeStyle = kenar;
    c.stroke();
  }

  function yaz(c, metin, x, y, renk = beyaz, font = yazi) {
    c.font = font;
    c.fillStyle = renk;
    c.fillText(metin, Math.round(x), Math.round(y));
  }

  // Görüş hacminin sekiz köşesinin yatay izdüşümünden dış sınırı çıkar.
  // Böylece kameranın eğimi, yalpa ve düşey bakış da hesaba katılır.
  function gorusSiniri(s) {
    const R = s.mavlink.cam_R_enu;
    if (!R || !(s.fx > 0 && s.fy > 0 && s.z_max_m > 0)) return [];
    const p = [];
    for (const z of [s.z_min_m || 0, s.z_max_m]) {
      for (const u of [0, s.stereo_w]) for (const v of [0, s.stereo_h]) {
        const x = (u - s.cx) / s.fx, y = (v - s.cy) / s.fy;
        p.push([z * (x * R[0] + y * R[1] + R[2]), -z * (x * R[3] + y * R[4] + R[5])]);
      }
    }
    p.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    function yarim() {
      const h = [];
      for (const q of p) {
        while (h.length > 1) {
          const a = h[h.length - 2], b = h[h.length - 1];
          if ((b[0] - a[0]) * (q[1] - a[1]) > (b[1] - a[1]) * (q[0] - a[0])) break;
          h.pop();
        }
        h.push(q);
      }
      h.pop();
      return h;
    }
    const alt = yarim();
    p.reverse();
    return alt.concat(yarim());
  }

  // Her yatay hücrenin yüksekliğini 32 bitlik doluluk maskesinde sakla.
  // Dilimler görünür aralıktan türetilir, sabit bir zemin/tavan gerekmez.
  // Aynı yükseklikte en az iki komşu hücrenin desteklediği yüzeyler görünür.
  // Parlaklık destekli katman sayısıdır, geçiş güvenliği ölçüsü değildir.
  function yuzey(doku, alan, veri, voxel) {
    const { posArr, seenArr, keyArr, highWater, canliHarita, ttl, now } = veri;
    const { w, h, merkez, olcek } = alan;
    const adim = Math.max(2 * voxel, Math.max(w, h) / (olcek * 300));
    const sutun = Math.ceil(w / (olcek * adim)) + 10;
    const satir = Math.ceil(h / (olcek * adim)) + 10;
    const sol = Math.floor((merkez[0] - w / (2 * olcek)) / adim) - 5;
    const ust = Math.ceil((merkez[1] + h / (2 * olcek)) / adim) + 5;
    const n = sutun * satir;
    const taze = new Float32Array(n);
    const kat = new Uint32Array(n);
    const hucre = new Int32Array(highWater);
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < highWater; i++) {
      if (keyArr[i] < 0 || (canliHarita && now - seenArr[i] >= ttl)) continue;
      const x = Math.floor(posArr[i * 3] / adim) - sol;
      const y = ust - 1 - Math.floor(-posArr[i * 3 + 2] / adim);
      if (x < 1 || x >= sutun - 1 || y < 1 || y >= satir - 1) continue;
      const z = posArr[i * 3 + 1], j = y * sutun + x;
      min = Math.min(min, z);
      max = Math.max(max, z);
      hucre[i] = j;
      taze[j] = Math.max(taze[j], seenArr[i]);
    }
    if (min > max) return null;
    const dilim = Math.max(0.2, Math.ceil((max - min) / (31 * voxel)) * voxel);
    // Dilim sınırlarının en düşük noktayla birlikte titremesini önle.
    const taban = Math.floor(min / dilim);
    for (let i = 0; i < highWater; i++) {
      if (hucre[i]) kat[hucre[i]] |= 1 << (Math.floor(posArr[i * 3 + 1] / dilim) - taban);
    }
    if (doku.width !== sutun || doku.height !== satir) {
      doku.width = sutun;
      doku.height = satir;
    }
    const dc = doku.getContext("2d");
    const im = dc.createImageData(sutun, satir);
    const komsu = [-sutun - 1, -sutun, -sutun + 1, -1, 1, sutun - 1, sutun, sutun + 1];
    for (let j = 0; j < n; j++) {
      if (!kat[j]) continue;
      let bir = 0, iki = 0;
      for (const k of komsu) {
        const m = kat[j + k];
        const yakin = m | (m >>> 1) | (m << 1);
        iki |= bir & yakin;
        bir |= yakin;
      }
      let destek = kat[j] & iki;
      if (!destek) continue;
      let yogunluk = 0;
      while (destek && yogunluk < 5) { destek &= destek - 1; yogunluk++; }
      const solma = canliHarita ? sinirla((ttl - now + taze[j]) / (ttl * 0.5), 0, 1) : 1;
      const b = j * 4;
      im.data[b] = 43 + 9 * yogunluk;
      im.data[b + 1] = 140 + 16 * yogunluk;
      im.data[b + 2] = 164 + 9 * yogunluk;
      im.data[b + 3] = (35 + 33 * yogunluk) * solma;
    }
    dc.putImageData(im, 0, 0);
    return { sol: sol * adim, ust: ust * adim, adim, zaman: now, canli: canliHarita };
  }

  class UstHarita {
    constructor(host, bag) {
      this.host = host;
      this.bag = bag;
      this.katman = document.createElement("div");
      this.tuval = document.createElement("canvas");
      this.doku = document.createElement("canvas");
      Object.assign(this.katman.style, { position: "absolute", inset: "0", zIndex: 7, overflow: "hidden" });
      Object.assign(this.tuval.style, { width: "100%", height: "100%", touchAction: "none", cursor: "grab" });
      this.tuval.setAttribute("aria-label", "Üstten harita. Ok tuşlarıyla kaydır, artı ve eksiyle ölçeği değiştir, 0 tuşuyla merkeze dön.");
      this.tuval.tabIndex = 0;
      this.katman.appendChild(this.tuval);
      host.appendChild(this.katman);
      this.c = this.tuval.getContext("2d", { alpha: false });
      this.takip = true;
      this.merkez = [0, 0];
      this.zoom = 1;
      this.olcek = 1;
      this.rota = [];
      this.komutlar();
      this.goster(false);
    }

    goster(acik) {
      this.katman.hidden = !acik;
      this.host.classList.toggle("ust-acik", acik);
      this.parmak.clear();
      this.tuval.style.cursor = "grab";
      this.sonCizim = -Infinity;
      this.yuzey = null;
    }

    takipEt(acik) {
      this.takip = acik;
      this.sonCizim = -Infinity;
    }

    merkezle() {
      this.zoom = 1;
      this.takipEt(true);
      this.bag.onTakip(true);
    }

    sifirla() {
      this.rota.length = 0;
      this.guven = false;
      this.yuzey = null;
      this.sonCizim = -Infinity;
    }

    kesildi() {
      this.sifirla();
      this.guven = false;
      this.st = null;
      this.sonDurum = -Infinity;
    }

    durum(st) {
      const m = st.mavlink;
      const zaman = performance.now();
      const guven = !!(m.connected && gecerli(m.cam_pos_enu) && Number.isFinite(m.yaw_deg) &&
          m.cam_R_enu?.length === 9 && m.cam_R_enu.every(Number.isFinite) &&
          (m.pose_mode === "ekf" || (m.pose_mode === "vo" && m.vo_inlier > 0)));
      if (!guven || zaman - this.sonDurum > 1200 || !this.st ||
          m.pose_mode !== this.st.mavlink.pose_mode || st.reset_epoch !== this.st.reset_epoch) this.sifirla();
      // HTTP yanıtı gelse bile aynı çekim tekrarlanıyorsa güncel sayma.
      if (!Number.isFinite(st.capture_s) || st.capture_s !== this.st?.capture_s) {
        this.sonDurum = zaman - Math.max(0, st.age_ms || 0);
      }
      this.st = st;
      this.guven = guven;
      this.gorus = gorusSiniri(st);
      if (!guven) return;
      const p = m.cam_pos_enu, son = this.rota[this.rota.length - 1];
      const uzaklik = son ? Math.hypot(p[0] - son[0], p[1] - son[1]) : Infinity;
      if (uzaklik > 3) this.rota.length = 0;
      if (uzaklik >= 0.06) this.rota.push(p);
      if (this.rota.length > 300) this.rota.shift();
    }

    komutlar() {
      const tuslar = document.createElement("div");
      Object.assign(tuslar.style, { position: "absolute", right: "10px", bottom: "10px", display: "flex", gap: "4px" });
      this.katman.appendChild(tuslar);
      for (const [metin, aciklama, oran] of [["−", "Uzaklaştır", 0.8], ["+", "Yakınlaştır", 1.25], ["◎", "Merkezle ve dronu izle", 0]]) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = metin;
        b.title = aciklama;
        b.setAttribute("aria-label", aciklama);
        Object.assign(b.style, { width: "32px", height: "32px", fontSize: "18px", justifyContent: "center" });
        b.addEventListener("click", () => oran ? this.kaydir(0, 0, oran) : this.merkezle());
        tuslar.appendChild(b);
      }
      const c = this.tuval, p = this.parmak = new Map();
      c.addEventListener("dblclick", () => this.merkezle());
      c.addEventListener("wheel", e => {
        e.preventDefault();
        const oran = Math.exp(-sinirla(e.deltaY * (e.deltaMode ? 16 : 1), -180, 180) / 540);
        this.kaydir(0, 0, oran, e.offsetX, e.offsetY);
      }, { passive: false });
      c.addEventListener("keydown", e => {
        const komut = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40],
          "+": [0, 0, 1.25], "=": [0, 0, 1.25], "-": [0, 0, 0.8] }[e.key];
        if (e.key === "0" || e.key === "Home") this.merkezle();
        else if (komut) this.kaydir(...komut);
        else return;
        e.preventDefault();
      });
      c.addEventListener("pointerdown", e => {
        if (e.button !== 0 || p.size >= 2) return;
        c.setPointerCapture(e.pointerId);
        p.set(e.pointerId, e);
        c.style.cursor = "grabbing";
      });
      c.addEventListener("pointermove", e => {
        const eski = p.get(e.pointerId);
        if (!eski) return;
        p.set(e.pointerId, e);
        const diger = [...p.values()].find(a => a !== e);
        const ara = a => Math.max(10, Math.hypot(diger.clientX - a.clientX, diger.clientY - a.clientY));
        this.kaydir((e.clientX - eski.clientX) / p.size, (e.clientY - eski.clientY) / p.size,
          diger ? ara(e) / ara(eski) : 1);
      });
      for (const olay of ["pointerup", "pointercancel", "lostpointercapture"]) {
        c.addEventListener(olay, e => {
          p.delete(e.pointerId);
          if (!p.size) c.style.cursor = "grab";
        });
      }
    }

    kaydir(dx, dy, oran = 1, x, y) {
      if (dx || dy) {
        if (this.takip) {
          this.takipEt(false);
          this.bag.onTakip(false);
        }
        this.merkez[0] -= dx / this.olcek;
        this.merkez[1] += dy / this.olcek;
      }
      const zoom = sinirla(this.zoom * oran, 0.1, 8);
      if (!this.takip && Number.isFinite(x) && Number.isFinite(y)) {
        const fark = (1 - this.zoom / zoom) / this.olcek;
        this.merkez[0] += (x - this.w / 2) * fark;
        this.merkez[1] -= (y - this.h / 2) * fark;
      }
      this.zoom = zoom;
      this.sonCizim = -Infinity;
    }

    // Piksel koordinatları, doğu sağa ve kuzey yukarı.
    xy(p) {
      return [this.w / 2 + (p[0] - this.merkez[0]) * this.olcek,
              this.h / 2 - (p[1] - this.merkez[1]) * this.olcek];
    }

    izgarayiCiz() {
      const { c, w, h, olcek } = this;
      const [x0, y0] = this.xy([0, 0]);
      // Ana aralık ölçek çubuğunun uzunluğu ile aynı, ince çizgiler yarısı.
      const adim = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].find(a => a * olcek >= 42) || 100;
      const k = adim * olcek;
      for (const a of [0.5, 0]) {
        c.beginPath();
        for (let i = Math.floor(-x0 / k); i <= (w - x0) / k; i++) {
          const x = Math.round(x0 + (i + a) * k) + 0.5;
          c.moveTo(x, 0); c.lineTo(x, h);
        }
        for (let i = Math.floor(-y0 / k); i <= (h - y0) / k; i++) {
          const y = Math.round(y0 + (i + a) * k) + 0.5;
          c.moveTo(0, y); c.lineTo(w, y);
        }
        c.lineWidth = 1;
        c.strokeStyle = a ? "#132235" : "#1e3349";
        c.stroke();
      }
      cizgi(c, [[0, y0], [w, y0]], "#33536e");
      cizgi(c, [[x0, 0], [x0, h]], "#33536e");
      this.adim = adim;
    }

    yuzeyiCiz(veri) {
      const { c, doku, olcek } = this;
      // Doku dünyaya sabitlenir, iki güncelleme arasında yalnızca taşınır.
      if (!this.yuzey || veri.now - this.yuzey.zaman >= 0.24 || veri.canliHarita !== this.yuzey.canli) {
        this.yuzey = yuzey(doku, this, veri, this.st.voxel_size || 0.08) ||
          { zaman: veri.now, canli: veri.canliHarita };
      }
      if (!this.yuzey.adim) return;
      const { sol, ust, adim } = this.yuzey;
      const [x, y] = this.xy([sol, ust]);
      c.drawImage(doku, x, y, doku.width * adim * olcek, doku.height * adim * olcek);
    }

    gorusuCiz(x, y) {
      const { c, olcek } = this;
      c.beginPath();
      for (const [d, k] of this.gorus) c.lineTo(x + d * olcek, y + k * olcek);
      c.closePath();
      c.fillStyle = "rgba(34, 211, 238, 0.075)";
      c.fill();
      c.lineWidth = 1.2;
      c.strokeStyle = "#3995ac";
      c.stroke();
      const R = this.st.mavlink.cam_R_enu;
      if (R) {
        const z = this.st.z_max_m * olcek;
        c.setLineDash([4, 6]);
        cizgi(c, [[x, y], [x + R[2] * z, y - R[5] * z]], "#51b5c9");
        c.setLineDash([]);
      }
      cizgi(c, this.rota.map(p => this.xy(p)), "#72c1eb", 2);
    }

    dronuCiz(x, y) {
      const c = this.c;
      c.save();
      c.translate(x, y);
      c.rotate(this.st.mavlink.yaw_deg * Math.PI / 180);
      daire(c, 0, 0, 18, "#092236", "#3f95ae");
      cizgi(c, [[0, -13], [9, 10], [0, 6], [-9, 10], [0, -13]], beyaz, 1.5);
      c.fillStyle = camgobegi;
      c.fill();
      c.restore();
    }

    izleriCiz(now, dron) {
      const { c, w, h } = this;
      const { izler, adOf, gorunur, renk, katOf, hizBilgi } = this.bag;
      const yasak = [[dron[0] - 21, dron[1] - 21, 42, 42]];
      const hedefler = [];
      for (const iz of izler.values()) {
        if (!gecerli(iz.pos) || !iz.tr?.has_depth || !gorunur(iz.tr) || now - iz.son > 0.5) continue;
        const [x, y] = this.xy(iz.pos);
        if (x < 0 || x > w || y < 0 || y > h) continue;
        const r = renk[katOf(iz.tr)] || beyaz, hb = hizBilgi(iz);
        const hareket = hb.guvenilir && hb.hareketli && gecerli(hb.p2);
        if (hareket) {
          cizgi(c, iz.hist.map(q => this.xy(q.p)), r, 2);
          const [ex, ey] = this.xy(hb.p2);
          cizgi(c, [[x, y], [ex, ey]], sari, 2);
          const aci = Math.atan2(ey - y, ex - x);
          const uc = a => [ex - 8 * Math.cos(aci + a), ey - 8 * Math.sin(aci + a)];
          cizgi(c, [uc(-0.48), [ex, ey], uc(0.48)], sari, 2);
          yasak.push([ex - 8, ey - 8, 16, 16]);
        }
        yasak.push([x - 9, y - 9, 18, 18]);
        const deger = hareket ? ondalik(hb.hiz) + " m/s" :
          (iz.tr.distance_m > 0 ? ondalik(iz.tr.distance_m) + " m" : "");
        hedefler.push({ x, y, r, id: "#" + iz.id, ad: adOf(iz.tr), deger, hareket });
      }
      for (const { x, y, r, id, ad, deger } of hedefler) {
        // Önce tam etiket, kalabalık bölgelerde yalnızca kimlik.
        c.font = yazi;
        etiket: for (const metin of [ad + "  " + id + (deger ? "   ·   " + deger : ""), id]) {
          const a = Math.ceil(c.measureText(metin).width) + 16, b = 22;
          for (const [dx, dy] of [[14, -b-8], [14, 8], [-a-14, -b-8], [-a-14, 8], [-a/2, -b-16], [-a/2, 16]]) {
            const u = Math.round(x + dx), v = Math.round(y + dy);
            if (u < 6 || v < 49 || u + a > w - 6 || v + b > h - 49) continue;
            if (yasak.some(([i, j, l, m]) => i < u+a+3 && i+l > u-3 && j < v+b+3 && j+m > v-3)) continue;
            yasak.push([u, v, a, b]);
            cizgi(c, [[x, y], [sinirla(x, u+6, u+a-6), sinirla(y, v, v+b)]], r);
            kart(c, u, v, a, b, r);
            yaz(c, metin, u+8, v+11);
            break etiket;
          }
        }
      }
      for (const { x, y, r } of hedefler) daire(c, x, y, 6, r, beyaz, 1.5);
      return hedefler.some(a => a.hareket);
    }

    bilgiCiz(uyari, ok) {
      const { c, w, h, adim, olcek, st } = this;
      const m = st?.mavlink;
      const boy = adim * olcek, olcu = String(adim).replace(".", ",") + " m";
      const durum = uyari || (m.pose_mode === "ekf" ? "EKF" : "VO · " + m.vo_inlier + " nokta");
      c.font = yazi;
      const ek = !uyari && !st.calibrated ? "   ·   Mesafe yaklaşık" : "";
      const tam = c.measureText(durum + ek).width < w - 100 ? durum + ek : durum;
      const bilgiW = c.measureText(tam).width + 33;
      kart(c, 10, 10, bilgiW, 28);
      daire(c, 25, 24, 3.5, uyari ? sari : "#4ade80");
      yaz(c, tam, 36, 24, uyari ? sari : beyaz);
      if (!uyari) {
        const [d, k] = m.cam_pos_enu;
        const konum = "D " + ondalik(d) + " m   K " + ondalik(k) + " m";
        const pusula = w - 30;
        if (w > bilgiW + 70) {
          daire(c, pusula, 30, 20, "#0b192b", "#34506b");
          yaz(c, "K", pusula - 4, 20);
          cizgi(c, [[pusula-6, 41], [pusula, 28], [pusula+6, 41]], camgobegi, 2);
          const aci = Math.round(m.yaw_deg + 360) % 360;
          if (w > bilgiW + 106) yaz(c, aci + "°", w-88, 28, camgobegi, sayi);
        }
        c.font = sayi;
        const konumW = c.measureText(konum).width;
        if (w > konumW + boy + 230) yaz(c, konum, boy + 92, h - 25, "#bdd4eb", sayi);
        if (w > 670) {
          const sol = w - (ok ? 354 : 244);
          for (let i = 0; i < 3; i++) cizgi(c, [[sol+i*5, h-20], [sol+i*5, h-24-i*4]], ["#366780","#438c9b","#60c7cb"][i], 3);
          yaz(c, "Stereo yüzeyi", sol + 20, h - 25, "#b9d6e1");
          if (ok) yaz(c, "➜  2 sn tahmin", sol + 118, h - 25, sari);
        }
      }
      if (boy + 200 < w) {
        kart(c, 10, h - 39, boy + 64, 28);
        cizgi(c, [[20, h-28], [20, h-22], [20+boy, h-22], [20+boy, h-28]], beyaz, 1.5);
        yaz(c, olcu, 29 + boy, h - 25);
      }
    }

    ciz(veri) {
      const zaman = performance.now();
      if (this.katman.hidden || zaman - this.sonCizim < 45) return;
      const w = this.w = this.host.clientWidth, h = this.h = this.host.clientHeight;
      if (w < 10 || h < 10) return;
      this.sonCizim = zaman;
      const { c, tuval, st } = this, m = st?.mavlink;
      const pr = Math.min(2, window.devicePixelRatio || 1);
      if (tuval.width !== Math.round(w * pr) || tuval.height !== Math.round(h * pr)) {
        tuval.width = Math.round(w * pr);
        tuval.height = Math.round(h * pr);
        this.yuzey = null;
      }
      c.setTransform(pr, 0, 0, pr, 0, 0);
      c.textBaseline = "middle";
      c.lineJoin = "round";
      c.fillStyle = "#0a1524";
      c.fillRect(0, 0, w, h);
      const uyari = !st ? "Konum bekleniyor" :
        zaman - this.sonDurum > 1200 ? "Veri akışı kesildi" :
        !m.connected ? "MAVLink bağlantısı yok" :
        !this.guven ? "Konum kayıp · harita beklemede" : "";
      if (!uyari && this.takip) this.merkez = m.cam_pos_enu.slice(0, 2);
      this.olcek = Math.min(w, h) * this.zoom / 10;
      this.izgarayiCiz();
      let ok = false;
      if (!uyari) {
        this.yuzeyiCiz(veri);
        const dron = this.xy(m.cam_pos_enu);
        this.gorusuCiz(...dron);
        ok = this.izleriCiz(veri.now, dron);
        this.dronuCiz(...dron);
      }
      this.bilgiCiz(uyari, ok);
    }
  }

  window.UstHarita = UstHarita;
})();
