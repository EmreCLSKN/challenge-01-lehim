// node stereo/test/test_hareket.js
"use strict";
const assert = require("node:assert/strict");
require("../web/hareket.js");
const { guncelle, bilgi, sifirla } = globalThis.MerlinHareket;

// Sentetik kamera kuzeye bakıyor. Her adımda konumu ve yönü değişebilir.
// p, motorun kameradan ENU'ya dönüştürdüğü (ölçüm hatası dahil) konum.
function kare(iz, t, p, ayar = {}) {
  const a = ayar.aci || 0, s = Math.sin(a), c = Math.cos(a);
  const k = ayar.kamera || [0, 0, 1];
  const mavlink = { connected: true, pose_mode: "vo", vo_inlier: 48, cam_pos_enu: k,
    cam_R_enu: [c, 0, s, -s, 0, c, 0, -1, 0], ...ayar.poz };
  const st = { capture_s: 300000 + t, reset_epoch: 1, mavlink, ...ayar.st };
  const tr = { id: 28, world_enu: p, has_depth: true, samples: 240, conf_avg: 6,
    distance_m: (p[0] - k[0]) * s + (p[1] - k[1]) * c, sigma_z_m: 0.15, ...ayar.tr };
  guncelle(iz, st, tr);
  return bilgi(iz);
}

// Dönen ve ötelenen kameradan bakılan sabit hedef. Yakında odometri
// ve kutu kayması, uzakta daha yüksek stereo gürültüsü var.
for (const uzak of [false, true]) {
  const iz = {};
  for (let i = 0; i < 160; i++) {
    const t = i / 8, hata = (uzak ? 0.26 : 0.03) * Math.sin(1.79 * i);
    const p = [0.12 * Math.sin(2 * t), (uzak ? 7 : 3) + hata, 1 + hata / 2];
    const b = kare(iz, t, p, {
      kamera: [0.8 * Math.sin(t), 0.5 * Math.cos(t), 1], aci: 0.35 * Math.sin(t),
      tr: { sigma_z_m: uzak ? 1.25 : 0.25 }
    });
    assert.equal(b.hareketli, false);
    assert.equal(b.p2, null);
  }
  assert.ok(iz.hist.length <= 33);
}

// Kamera hızına bağlı eşik. 0,5 m/s'lik poz sürüklenmesi bu harekette
// güvenle ayırt edilemiyor. Aynı hız sabit kamerada görülebiliyor.
for (const kameraHareketli of [true, false]) {
  const iz = {};
  for (let i = 0; i <= 16; i++) {
    const t = i / 8;
    const b = kare(iz, t, [0.5 * t, 3, 1], kameraHareketli ?
      { kamera: [1.4 * t, 0, 1], aci: 0.25 * t } : {});
    if (kameraHareketli) assert.equal(b.hareketli, false);
  }
  assert.equal(bilgi(iz).hareketli, !kameraHareketli);
}

function yuruyen(poz) {
  const iz = {};
  for (let i = 0; i <= 16; i++) {
    const t = i / 8 + (i % 2) * 0.04;
    const n = 0.015 * Math.sin(i);
    const p = [1.2 * t + n, 3 + 0.4 * t - n, 1 + n];
    const b = kare(iz, t, p, { kamera: [t, 0, 1], aci: 0.18 * t, poz });
    if (i < 5) assert.equal(b.p2, null);
  }
  const b = bilgi(iz);
  assert.equal(b.durum, "hareketli");
  assert.equal(b.sure, 2);
  assert.ok(Math.abs(b.hiz - Math.hypot(1.2, 0.4)) < 0.05);
  assert.ok(Math.abs(b.yon - 71.565) < 2);
  assert.ok(Math.hypot(b.p2[0] - 4.8, b.p2[1] - 4.6, b.p2[2] - 1) < 0.1);
  return iz;
}
yuruyen({ pose_mode: "ekf", vo_inlier: 0 });

const sabit = [2.4, 3.8, 1];
const duran = yuruyen();
for (let i = 1; i <= 16; i++) {
  const b = kare(duran, 2 + i / 8, sabit, { kamera: [2, 0, 1], aci: 0.36 });
  if (i >= 5) assert.equal(b.p2, null);
}
assert.equal(bilgi(duran).durum, "duruyor");

// Tek derinlik basamağı sabit nesneyi hareketli yapmamalı.
const basamak = {};
for (let i = 0; i < 40; i++) {
  const b = kare(basamak, i / 8, [0, i < 20 ? 3.2 : 3.8, 1]);
  assert.equal(b.hareketli, false);
}

// Geçersiz poz, derinlik veya saat gelince eski hız ve tahmin anında gider.
for (const ayar of [
  { poz: { connected: false } }, { poz: { pose_mode: "vo-kayip" } },
  { poz: { pose_mode: "camera" } }, { poz: { pose_mode: "attitude" } },
  { poz: { vo_inlier: 0 } }, { poz: { cam_R_enu: [] } },
  { tr: { has_depth: false } }, { tr: { samples: 5 } }, { tr: { conf_avg: 2.8 } },
  { tr: { sigma_z_m: 2 } }, { tr: { distance_m: 6 } },
  { tr: { world_enu: [5, 6, 1] } }, { st: { capture_s: NaN } },
  { kamera: [4, 0, 1] }, { aci: 1.4 }
]) {
  const iz = yuruyen();
  const b = kare(iz, 2.125, sabit, { kamera: [2, 0, 1], aci: 0.36, ...ayar });
  assert.equal(b.durum, "belirsiz");
  assert.equal(b.p2, null);
  assert.equal(iz.v, null);
  assert.equal(iz.pos, null);
}

// Kaynak, kimlik veya harita değişince geçmiş yeni konuma taşınmamalı.
for (const ayar of [
  { poz: { pose_mode: "ekf" } }, { tr: { id: 29 } }, { st: { reset_epoch: 2 } },
  { st: { capture_s: 300001 } }, { st: { capture_s: 300003 } }
]) {
  const iz = yuruyen();
  const b = kare(iz, 2.125, sabit, ayar);
  assert.equal(b.guvenilir, false);
  assert.equal(iz.hist.length, 1);
}
const iz = yuruyen(), once = bilgi(iz);
for (let i = 0; i < 100; i++) kare(iz, 2, sabit);
assert.deepEqual(bilgi(iz), once);
assert.equal(iz.hist.length, 17);
sifirla(iz);
assert.equal(bilgi(iz).p2, null);
assert.equal(bilgi(undefined).durum, "belirsiz");
console.log("Hareket ve 2 saniyelik tahmin testleri geçti.");
