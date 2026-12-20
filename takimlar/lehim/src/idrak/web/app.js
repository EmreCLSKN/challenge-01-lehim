(function () {
  "use strict";

  const cekim = /(?:^|[?&])cekim=1(?:&|$)/.test(window.location.search || "");

  // =====================================================================
  // İDRAK — Stereo 3B saha farkındalığı arayüzü (tamamen çevrimdışı)
  //  - Canlı kamera + YOLOX tespit kutuları + dünya hızının kameraya izdüşümü
  //  - DMPAC SDE derinlik videosu
  //  - Three.js nokta bulutu (canlı/kalıcı), hedeflerin 3B konumu,
  //    hız vektörü, 2 sn sonraki tahmini konum, XY / XZ / YZ / 3B görünüm
  // =====================================================================

  // --- WebRTC WHEP alıcısı (MediaMTX) ---
  function startWhepPlayer(videoEl, badgeEl, pathName) {
    const url = `http://${window.location.hostname}:8889/${pathName}/whep`;
    let pc = null;
    let resourceUrl = null;
    let timer = null;

    async function cleanup() {
      if (pc) {
        try { pc.close(); } catch (_) {}
        pc = null;
      }
      if (resourceUrl) {
        try { fetch(resourceUrl, { method: "DELETE" }).catch(() => {}); } catch (_) {}
        resourceUrl = null;
      }
    }

    async function connect() {
      await cleanup();
      badgeEl.textContent = `${pathName}: bağlanıyor...`;
      badgeEl.style.display = "block";
      try {
        pc = new RTCPeerConnection({ iceServers: [] });
        pc.addTransceiver("video", { direction: "recvonly" });
        pc.ontrack = (ev) => {
          if (ev.streams && ev.streams[0]) {
            videoEl.srcObject = ev.streams[0];
          } else {
            const ms = new MediaStream();
            ms.addTrack(ev.track);
            videoEl.srcObject = ms;
          }
          badgeEl.style.display = "none";
        };
        pc.onconnectionstatechange = () => {
          if (!pc) return;
          if (pc.connectionState === "failed" || pc.connectionState === "disconnected" || pc.connectionState === "closed") {
            badgeEl.textContent = `${pathName}: yeniden bağlanıyor...`;
            badgeEl.style.display = "block";
            scheduleRetry(2000);
          }
        };
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);
        if (pc.iceGatheringState !== "complete") {
          await new Promise((resolve) => {
            const t = setTimeout(resolve, 450);
            pc.addEventListener("icegatheringstatechange", () => {
              if (pc && pc.iceGatheringState === "complete") {
                clearTimeout(t);
                resolve();
              }
            });
          });
        }
        const resp = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/sdp" },
          body: pc.localDescription.sdp
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const loc = resp.headers.get("Location");
        if (loc) resourceUrl = new URL(loc, url).toString();
        const answerSdp = await resp.text();
        await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
      } catch (err) {
        badgeEl.textContent = `${pathName}: bekleniyor (${err.message || err})`;
        badgeEl.style.display = "block";
        scheduleRetry(2500);
      }
    }

    function scheduleRetry(ms) {
      if (timer) clearTimeout(timer);
      timer = setTimeout(connect, ms);
    }

    connect();
  }

  // --- Sınıflar: kategori, Türkçe ad, renk ---
  const KAT = {
    person: "insan",
    bicycle: "arac", car: "arac", motorcycle: "arac", bus: "arac", train: "arac", truck: "arac", boat: "arac",
    airplane: "hava", bird: "hava", kite: "hava",
    cat: "hayvan", dog: "hayvan", horse: "hayvan", sheep: "hayvan", cow: "hayvan",
    elephant: "hayvan", bear: "hayvan", zebra: "hayvan", giraffe: "hayvan"
  };
  const TR = {
    person: "İNSAN", bicycle: "BİSİKLET", car: "ARABA", motorcycle: "MOTOSİKLET", bus: "OTOBÜS",
    train: "TREN", truck: "KAMYON", boat: "TEKNE", airplane: "UÇAK", bird: "KUŞ", kite: "UÇURTMA",
    cat: "KEDİ", dog: "KÖPEK", horse: "AT", sheep: "KOYUN", cow: "İNEK", elephant: "FİL", bear: "AYI",
    backpack: "SIRT ÇANTASI", handbag: "ÇANTA", suitcase: "VALİZ", umbrella: "ŞEMSİYE",
    chair: "SANDALYE", couch: "KOLTUK", bed: "YATAK", "dining table": "MASA", toilet: "KLOZET",
    bottle: "ŞİŞE", cup: "BARDAK", laptop: "LAPTOP", "cell phone": "TELEFON", tv: "EKRAN",
    keyboard: "KLAVYE", mouse: "FARE", book: "KİTAP", clock: "SAAT", "potted plant": "SAKSI",
    "sports ball": "TOP", bench: "BANK", "traffic light": "TRAFİK IŞIĞI", "stop sign": "DUR LEVHASI"
  };
  const RENK = { insan: "#ef4444", arac: "#f59e0b", hava: "#a855f7", hayvan: "#22c55e", diger: "#38bdf8" };
  const KAT_BOY = { insan: 1.7, arac: 1.5, hava: 0.6, hayvan: 0.8, diger: 0.6 };
  const katAcik = { insan: true, arac: true, hava: true, hayvan: true, diger: true };
  try {
    const k = JSON.parse(localStorage.getItem("idrak-kat") || "null");
    if (k) Object.assign(katAcik, k);
  } catch (_) {}

  function katOf(tr) { return KAT[tr.label] || "diger"; }
  function adOf(tr) { return TR[tr.label] || String(tr.label || "nesne").toLocaleUpperCase("tr-TR"); }
  function guvenliMetin(s) {
    return s.replace(/[&<>"]/g, a => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"})[a]);
  }
  function gorunur(tr) { return !!katAcik[katOf(tr)]; }

  const T0 = performance.now();
  function simdi() { return (performance.now() - T0) / 1000; }

  const YONLER = ["K", "KD", "D", "GD", "G", "GB", "B", "KB"];
  function yonAdi(derece) { return YONLER[Math.round(derece / 45) % 8]; }

  // --- Three.js sahnesi ---
  const mapEl = document.getElementById("mapContainer");
  const labelsLayer = document.getElementById("labelsLayer");
  const viewTags = document.getElementById("viewTags");

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x070b12);

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  } catch (_) {
    // Üstten görünüm ve video katmanı WebGL olmayan cihazlarda da çalışır.
    renderer = { domElement: document.createElement("canvas") };
    document.querySelectorAll("button[data-view]").forEach(b => {
      if (b.dataset.view === "ust") return;
      b.disabled = true;
      b.title = "Bu görünüm için WebGL gerekiyor";
    });
  }
  renderer.domElement.style.position = "absolute";
  renderer.domElement.style.left = "0";
  renderer.domElement.style.top = "0";
  mapEl.insertBefore(renderer.domElement, labelsLayer);

  const FOV = 55;
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 600);
  camera.position.set(0, 3.5, 4);
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, -1, -3);

  const grid = new THREE.GridHelper(80, 80, 0x3b4a63, 0x1a2332);
  grid.position.y = -1.2;
  scene.add(grid);
  const eksen = new THREE.AxesHelper(0.8);
  scene.add(eksen);

  function enuToThree(e, n, u) {
    return new THREE.Vector3(e, u, -n);
  }

  // --- Nokta bulutu: yuvarlak noktalar, yüksekliğe göre renk, canlı modda solma ---
  const MAX_POINTS = 150000;
  const posArr = new Float32Array(MAX_POINTS * 3);
  const colArr = new Float32Array(MAX_POINTS * 3);
  const seenArr = new Float32Array(MAX_POINTS).fill(-1e6);
  const keyArr = new Float64Array(MAX_POINTS).fill(-1);
  const cloudGeo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(posArr, 3);
  const colAttr = new THREE.BufferAttribute(colArr, 3);
  const seenAttr = new THREE.BufferAttribute(seenArr, 1);
  for (const a of [posAttr, colAttr, seenAttr]) a.setUsage(THREE.DynamicDrawUsage);
  cloudGeo.setAttribute("position", posAttr);
  cloudGeo.setAttribute("aCol", colAttr);
  cloudGeo.setAttribute("aSeen", seenAttr);
  cloudGeo.setDrawRange(0, 0);

  const U = {
    uSize: { value: 0.07 },
    uScale: { value: 400 },
    uOrtho: { value: 0 },
    uGround: { value: -1.2 },
    uRange: { value: 3.5 },
    uMode: { value: 0 },
    uNow: { value: 0 },
    uTtl: { value: 15.0 },  // canli haritada nokta omru: VO kisa kopsa da harita ekranda kalsin (3,5 sn idi)
    uLive: { value: 1 }
  };
  const cloudMat = new THREE.ShaderMaterial({
    uniforms: U,
    transparent: true,
    depthWrite: true,
    vertexShader: `
      attribute vec3 aCol;
      attribute float aSeen;
      uniform float uSize, uScale, uOrtho, uGround, uRange, uMode, uNow, uTtl, uLive;
      varying vec3 vCol;
      varying float vA;
      vec3 turbo(float x) {
        x = clamp(x, 0.0, 1.0);
        vec4 kR = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
        vec2 kR2 = vec2(-152.94239396, 59.28637943);
        vec4 kG = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
        vec2 kG2 = vec2(4.27729857, 2.82956604);
        vec4 kB = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
        vec2 kB2 = vec2(-89.90310912, 27.34824973);
        vec4 v4 = vec4(1.0, x, x * x, x * x * x);
        vec2 v2 = v4.zw * v4.z;
        return vec3(dot(v4, kR) + dot(v2, kR2), dot(v4, kG) + dot(v2, kG2), dot(v4, kB) + dot(v2, kB2));
      }
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        float age = uNow - aSeen;
        vA = (uLive > 0.5) ? clamp(1.0 - (age - 1.2) / max(0.1, uTtl - 1.2), 0.0, 1.0) : 1.0;
        if (vA <= 0.0) {
          gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
          gl_PointSize = 0.0;
          vCol = vec3(0.0);
          return;
        }
        vCol = (uMode < 0.5) ? turbo(0.08 + 0.92 * clamp((position.y - uGround) / uRange, 0.0, 1.0)) : aCol;
        float s = (uOrtho > 0.5) ? uSize * uScale : uSize * uScale / max(0.1, -mv.z);
        gl_PointSize = clamp(s, 1.5, 28.0);
      }`,
    fragmentShader: `
      varying vec3 vCol;
      varying float vA;
      void main() {
        vec2 c = gl_PointCoord - vec2(0.5);
        float r2 = dot(c, c);
        if (r2 > 0.25) discard;
        float shade = 0.72 + 0.28 * (1.0 - r2 * 4.0);
        gl_FragColor = vec4(vCol * shade, vA);
      }`
  });
  const cloud = new THREE.Points(cloudGeo, cloudMat);
  cloud.frustumCulled = false;
  scene.add(cloud);

  const slotByKey = new Map();
  const freeSlots = [];
  let highWater = 0;
  let lastSeq = 0;
  let knownEpoch = -1;
  let canliHarita = true;
  let zeminY = null;

  function clearCloud() {
    ++voxelRequest;
    ust.sifirla();
    zeminY = null;
    slotByKey.clear();
    freeSlots.length = 0;
    highWater = 0;
    lastSeq = 0;
    seenArr.fill(-1e6);
    keyArr.fill(-1);
    seenAttr.needsUpdate = true;
    cloudGeo.setDrawRange(0, 0);
  }

  // Canlı modda bir süredir görülmeyen noktaların yuvasını boşalt
  function sweep() {
    if (!canliHarita) return;
    const now = simdi();
    const ttl = U.uTtl.value;
    for (let s = 0; s < highWater; ++s) {
      const k = keyArr[s];
      if (k >= 0 && now - seenArr[s] > ttl) {
        slotByKey.delete(k);
        keyArr[s] = -1;
        freeSlots.push(s);
      }
    }
  }

  // Zemin seviyesi: noktaların alt %5'i (ızgara ve renk skalası buna oturur)
  function zeminTahmini() {
    if (slotByKey.size < 300) return;
    const ys = [];
    const step = Math.max(1, Math.floor(highWater / 4000));
    for (let s = 0; s < highWater; s += step) if (keyArr[s] >= 0) ys.push(posArr[s * 3 + 1]);
    if (ys.length < 200) return;
    ys.sort((a, b) => a - b);
    const g = ys[Math.floor(ys.length * 0.05)];
    zeminY = zeminY === null ? g : zeminY * 0.7 + g * 0.3;
    grid.position.y = zeminY;
    U.uGround.value = zeminY;
  }

  // --- Drone simgesi (gövde = roll/pitch/yaw) + kamera görüş konisi (gövdeye göre montaj açısı) ---
  const droneGroup = new THREE.Group();
  const kameraGrubu = new THREE.Group();
  droneGroup.add(kameraGrubu);
  const qKamera = new THREE.Quaternion();
  const burun = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.22, 12).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0xef4444 }));
  burun.position.set(0, 0, -0.36);
  droneGroup.add(burun);
  droneGroup.add(new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.06, 0.24), new THREE.MeshBasicMaterial({ color: 0x1e3a5f })));
  const frameMat = new THREE.LineBasicMaterial({ color: 0x38bdf8 });
  const armGeom = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-0.22, 0, -0.22), new THREE.Vector3(0.22, 0, 0.22),
    new THREE.Vector3(0.22, 0, -0.22), new THREE.Vector3(-0.22, 0, 0.22)
  ]);
  droneGroup.add(new THREE.LineSegments(armGeom, frameMat));
  const rotorGeom = new THREE.RingGeometry(0.08, 0.11, 16);
  rotorGeom.rotateX(-Math.PI / 2);
  for (const [rx, rz] of [[-0.22, -0.22], [0.22, -0.22], [-0.22, 0.22], [0.22, 0.22]]) {
    const r = new THREE.Mesh(rotorGeom, new THREE.MeshBasicMaterial({ color: 0x7dd3fc, side: THREE.DoubleSide }));
    r.position.set(rx, 0.01, rz);
    droneGroup.add(r);
  }
  const frustumVerts = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(-0.9, 0.65, -2.0),
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.9, 0.65, -2.0),
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.9, -0.65, -2.0),
    new THREE.Vector3(0, 0, 0), new THREE.Vector3(-0.9, -0.65, -2.0),
    new THREE.Vector3(-0.9, 0.65, -2.0), new THREE.Vector3(0.9, 0.65, -2.0),
    new THREE.Vector3(0.9, 0.65, -2.0), new THREE.Vector3(0.9, -0.65, -2.0),
    new THREE.Vector3(0.9, -0.65, -2.0), new THREE.Vector3(-0.9, -0.65, -2.0),
    new THREE.Vector3(-0.9, -0.65, -2.0), new THREE.Vector3(-0.9, 0.65, -2.0)
  ]);
  kameraGrubu.add(new THREE.LineSegments(frustumVerts, new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.65 })));
  droneGroup.scale.setScalar(1.4);
  scene.add(droneGroup);

  // Drone'dan zemine dikey çizgi (irtifa)
  const stalkGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
  const stalk = new THREE.Line(stalkGeo, new THREE.LineDashedMaterial({ color: 0x38bdf8, dashSize: 0.15, gapSize: 0.1, transparent: true, opacity: 0.6 }));
  stalk.frustumCulled = false;
  scene.add(stalk);

  function ileriVektor() {
    return new THREE.Vector3(0, 0, -1).applyQuaternion(qKamera);
  }
  function yatayIleri() {
    const f = new THREE.Vector3(0, 0, -1).applyQuaternion(droneGroup.quaternion);
    f.y = 0;
    if (f.lengthSq() < 1e-4) return new THREE.Vector3(0, 0, -1);
    return f.normalize();
  }
  // Kameranın baktığı zemin noktası (takip ve 2B görünümlerin merkezi)
  function bakisNoktasi() {
    const f = ileriVektor();
    const p = droneGroup.position;
    const zy = zeminY === null ? p.y - 1.2 : zeminY;
    let d = 4;
    if (f.y < -0.1) d = Math.max(1, Math.min(15, (p.y - zy) / -f.y));
    return p.clone().addScaledVector(f, d);
  }

  // --- Hedefler (izler) ---
  const hedefGrubu = new THREE.Group();
  scene.add(hedefGrubu);
  const izler = new Map();

  function yeniIz(id, kat) {
    const renk = new THREE.Color(RENK[kat]);
    const boy = KAT_BOY[kat];
    const govde = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, boy, 14),
      new THREE.MeshBasicMaterial({ color: renk, transparent: true, opacity: 0.85 }));
    const halka = new THREE.Mesh(new THREE.RingGeometry(0.35, 0.45, 28).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: renk, side: THREE.DoubleSide }));
    const ok = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0xfacc15, 0.35, 0.22);
    const tahmin = new THREE.Mesh(new THREE.RingGeometry(0.28, 0.38, 28).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }));
    const tcGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
    const tahminCizgi = new THREE.Line(tcGeo, new THREE.LineDashedMaterial({ color: 0xfacc15, dashSize: 0.2, gapSize: 0.12 }));
    const izPos = new Float32Array(160 * 3);
    const izGeo = new THREE.BufferGeometry();
    izGeo.setAttribute("position", new THREE.BufferAttribute(izPos, 3));
    izGeo.setDrawRange(0, 0);
    const izCizgi = new THREE.Line(izGeo, new THREE.LineBasicMaterial({ color: renk, transparent: true, opacity: 0.55 }));
    for (const o of [tahminCizgi, izCizgi, ok]) o.frustumCulled = false;
    hedefGrubu.add(govde, halka, ok, tahmin, tahminCizgi, izCizgi);
    return { id, kat, boy, govde, halka, ok, tahmin, tahminCizgi, izCizgi, izPos,
             hist: [], v: null, son: 0, pos: null, tr: null };
  }

  function izSil(iz) {
    for (const o of [iz.govde, iz.halka, iz.tahmin, iz.tahminCizgi, iz.izCizgi]) {
      hedefGrubu.remove(o);
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    }
    hedefGrubu.remove(iz.ok);
    iz.ok.line.material.dispose();
    iz.ok.cone.material.dispose();
  }

  const hareket = window.MerlinHareket;
  function hizBilgi(iz) { return hareket.bilgi(iz); }

  // İki dünya noktasını aynı kamera pozu ile yansıt. Piksel kayması tek
  // başına hız değildir. Kamera döndüğünde sabit nesneye ok çizilmez.
  function yansit(st, p) {
    const m = st.mavlink, r = m.cam_R_enu;
    const d = p.map((a, i) => a - m.cam_pos_enu[i]);
    const c = k => d[0] * r[k] + d[1] * r[k+3] + d[2] * r[k+6];
    const z = c(2);
    if (!(z > .25)) return null;
    return [(st.fx * c(0) / z + st.cx) / st.stereo_w, (st.fy * c(1) / z + st.cy) / st.stereo_h];
  }

  function izleriGuncelle(st) {
    const now = simdi();
    for (const tr of st.tracks || []) {
      const kat = katOf(tr);
      let iz = izler.get(tr.id);
      if (!iz || iz.kat !== kat) {
        if (iz) izSil(iz);
        iz = yeniIz(tr.id, kat);
        izler.set(tr.id, iz);
      }
      iz.tr = tr;
      iz.son = now;

      hareket.guncelle(iz, st, tr);
    }
    for (const [id, iz] of izler) {
      if (iz.son !== now) hareket.sifirla(iz);
      if (now - iz.son > 1.5) {
        izSil(iz);
        izler.delete(id);
      }
    }

    for (const iz of izler.values()) {
      const vis = !!(iz.pos && gorunur(iz.tr));
      for (const o of [iz.govde, iz.halka, iz.izCizgi]) o.visible = vis;
      if (!vis) {
        iz.ok.visible = iz.tahmin.visible = iz.tahminCizgi.visible = false;
        continue;
      }
      const p = enuToThree(iz.pos[0], iz.pos[1], iz.pos[2]);
      iz.govde.position.copy(p);
      iz.halka.position.set(p.x, p.y - iz.boy / 2, p.z);

      const n = Math.min(iz.hist.length, 160);
      for (let i = 0; i < n; ++i) {
        const q = iz.hist[iz.hist.length - n + i].p;
        iz.izPos[i * 3] = q[0];
        iz.izPos[i * 3 + 1] = q[2];
        iz.izPos[i * 3 + 2] = -q[1];
      }
      iz.izCizgi.geometry.setDrawRange(0, n);
      iz.izCizgi.geometry.attributes.position.needsUpdate = true;

      const hb = hizBilgi(iz);
      iz.ok.visible = iz.tahmin.visible = iz.tahminCizgi.visible = hb.hareketli;
      if (hb.hareketli) {
        const vt = new THREE.Vector3(iz.v[0], iz.v[2], -iz.v[1]);
        const yol = vt.length() * hb.sure;
        iz.ok.position.copy(p);
        iz.ok.setDirection(vt.clone().normalize());
        iz.ok.setLength(Math.max(0.3, yol), Math.min(0.45, 0.15 + yol * 0.25), 0.22);
        const pr = p.clone().addScaledVector(vt, hb.sure);
        iz.tahmin.position.set(pr.x, pr.y - iz.boy / 2, pr.z);
        const a = iz.tahminCizgi.geometry.attributes.position;
        a.setXYZ(0, p.x, p.y - iz.boy / 2, p.z);
        a.setXYZ(1, pr.x, pr.y - iz.boy / 2, pr.z);
        a.needsUpdate = true;
        iz.tahminCizgi.computeLineDistances();
      }
    }
  }

  // --- Görünümler: 3B, XY (üstten), XZ (yandan), YZ (önden), dörtlü ---
  let gorunum = "ust";
  let takip = true;
  let orthoElle = false;
  let orthoYari = 8;
  const orthoMerkez = new THREE.Vector3(0, -1, -4);
  const ortho = {
    xy: new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000),
    xz: new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000),
    yz: new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000)
  };
  const GORUNUM_ADI = {
    "3d": "3B · sürükle: döndür · tekerlek: yakınlaş · çift tık: sıfırla",
    xy: "XY · Üstten (→ Doğu, ↑ Kuzey)",
    xz: "XZ · Yandan (→ Doğu, ↑ Yukarı)",
    yz: "YZ · Önden (→ Kuzey, ↑ Yukarı)"
  };

  function orthoYerlestir(ad, cam, asp) {
    cam.left = -orthoYari * asp;
    cam.right = orthoYari * asp;
    cam.top = orthoYari;
    cam.bottom = -orthoYari;
    const c = orthoMerkez;
    if (ad === "xy") {
      cam.position.set(c.x, c.y + 200, c.z);
      cam.up.set(0, 0, -1);
    } else if (ad === "xz") {
      cam.position.set(c.x, c.y, c.z + 200);
      cam.up.set(0, 1, 0);
    } else {
      cam.position.set(c.x + 200, c.y, c.z);
      cam.up.set(0, 1, 0);
    }
    cam.lookAt(c);
    cam.updateProjectionMatrix();
  }

  function etiketleriYaz() {
    if (gorunum === "quad") {
      viewTags.innerHTML =
        `<div class="quad-v"></div><div class="quad-h"></div>` +
        `<span class="view-tag" style="left:6px;top:6px">3B</span>` +
        `<span class="view-tag" style="left:calc(50% + 6px);top:6px">${GORUNUM_ADI.xy}</span>` +
        `<span class="view-tag" style="left:6px;top:calc(50% + 6px)">${GORUNUM_ADI.xz}</span>` +
        `<span class="view-tag" style="left:calc(50% + 6px);top:calc(50% + 6px)">${GORUNUM_ADI.yz}</span>`;
    } else {
      const ek = gorunum === "3d" ? "" : " · ızgara 1 m · sürükle: kaydır";
      viewTags.innerHTML = `<span class="view-tag" style="left:6px;top:6px">${GORUNUM_ADI[gorunum]}${ek}</span>`;
    }
  }

  const ust = new window.UstHarita(mapEl, {
    izler, adOf, gorunur, katOf, renk: RENK, hizBilgi,
    onTakip(acik) {
      takip = acik;
      if (acik) orthoElle = false;
      document.getElementById("btnFollow").classList.toggle("active", acik);
    }
  });

  function gorunumSec(v) {
    ust.goster(v === "ust");
    renderer.domElement.style.display = v === "ust" ? "none" : "block";
    document.getElementById("btnColorMode").disabled = v === "ust";
    if (v !== "ust") {
      // Üstten görünüm sırasında GPU'ya gönderilmemiş tüm değişiklikleri işle.
      for (const a of [posAttr, colAttr, seenAttr]) {
        a.updateRange.count = -1;
        a.needsUpdate = true;
      }
    }
    gorunum = v;
    document.querySelectorAll("button[data-view]").forEach((b) => b.classList.toggle("active", b.getAttribute("data-view") === v));
    controls.enabled = (v === "3d" || v === "quad");
    if (v !== "ust") etiketleriYaz();
  }

  function kameraSifirla() {
    const bak = bakisNoktasi();
    camera.position.copy(droneGroup.position).addScaledVector(yatayIleri(), -3.5).add(new THREE.Vector3(0, 2.8, 0));
    controls.target.copy(bak);
    orthoMerkez.copy(bak);
    orthoElle = false;
  }

  function takipGuncelle() {
    if (!takip) return;
    const bak = bakisNoktasi();
    const d = bak.clone().sub(controls.target).multiplyScalar(0.08);
    controls.target.add(d);
    camera.position.add(d);
    if (!orthoElle) orthoMerkez.lerp(bak, 0.08);
  }

  // 2B görünümde sürükleyerek kaydırma, tekerlekle yakınlaştırma
  let surukle = null;
  renderer.domElement.addEventListener("pointerdown", (e) => {
    if (gorunum === "3d" || gorunum === "quad") return;
    surukle = { x: e.clientX, y: e.clientY, c: orthoMerkez.clone() };
    renderer.domElement.setPointerCapture(e.pointerId);
  });
  renderer.domElement.addEventListener("pointermove", (e) => {
    if (!surukle) return;
    const mPerPx = (2 * orthoYari) / Math.max(1, mapEl.clientHeight);
    const dx = (e.clientX - surukle.x) * mPerPx;
    const dy = (e.clientY - surukle.y) * mPerPx;
    const c = surukle.c;
    if (gorunum === "xy") orthoMerkez.set(c.x - dx, c.y, c.z - dy);
    else if (gorunum === "xz") orthoMerkez.set(c.x - dx, c.y + dy, c.z);
    else if (gorunum === "yz") orthoMerkez.set(c.x, c.y + dy, c.z + dx);
    orthoElle = true;
  });
  renderer.domElement.addEventListener("pointerup", () => { surukle = null; });
  renderer.domElement.addEventListener("wheel", (e) => {
    if (gorunum === "3d" || gorunum === "quad") return;
    e.preventDefault();
    orthoYari = Math.max(1, Math.min(200, orthoYari * (e.deltaY > 0 ? 1.12 : 1 / 1.12)));
  }, { passive: false });
  renderer.domElement.addEventListener("dblclick", () => kameraSifirla());

  // --- 3B etiketler (DOM havuzu, her karede yeniden oluşturulmaz) ---
  const etiketHavuzu = [];
  function etiketleriCiz(cam, ox, oy, w, h) {
    let n = 0;
    for (const iz of izler.values()) {
      if (!iz.govde.visible) continue;
      const top = iz.govde.position.clone();
      top.y += iz.boy * 0.6;
      const p = top.project(cam);
      if (p.z > 1 || p.z < -1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1) continue;
      let div = etiketHavuzu[n];
      if (!div) {
        div = document.createElement("div");
        div.className = "label-3d";
        labelsLayer.appendChild(div);
        etiketHavuzu.push(div);
      }
      div.style.display = "block";
      div.style.left = `${(ox + (p.x * 0.5 + 0.5) * w).toFixed(1)}px`;
      div.style.top = `${(oy + (-p.y * 0.5 + 0.5) * h).toFixed(1)}px`;
      div.style.borderColor = RENK[iz.kat];
      const hb = hizBilgi(iz);
      const txt = `#${iz.id} ${adOf(iz.tr)} · ${iz.tr.distance_m.toFixed(1)} m` + (hb.hareketli ? ` · ${hb.hiz.toFixed(1)} m/s ${yonAdi(hb.yon)}` : "");
      if (div.textContent !== txt) div.textContent = txt;
      ++n;
    }
    for (let i = n; i < etiketHavuzu.length; ++i) etiketHavuzu[i].style.display = "none";
  }

  function gorunumCiz(v, w, h, pr) {
    let cam;
    if (v === "3d") {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      cam = camera;
      U.uOrtho.value = 0;
      U.uScale.value = pr * h / 2 / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
    } else {
      cam = ortho[v];
      orthoYerlestir(v, cam, w / h);
      U.uOrtho.value = 1;
      U.uScale.value = pr * h / (2 * orthoYari);
    }
    renderer.render(scene, cam);
  }

  // --- 2B tespit katmanı (kamera görüntüsü üstü) ---
  const vidLeft = document.getElementById("vidLeft");
  const overlayLeft = document.getElementById("overlayLeft");
  const ctxLeft = overlayLeft.getContext("2d");
  let latestState = null;

  function ok2B(ctx, x0, y0, x1, y1) {
    const a = Math.atan2(y1 - y0, x1 - x0);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 - 11 * Math.cos(a - 0.45), y1 - 11 * Math.sin(a - 0.45));
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - 11 * Math.cos(a + 0.45), y1 - 11 * Math.sin(a + 0.45));
    ctx.stroke();
  }

  function drawOverlay2D() {
    const rect = overlayLeft.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (overlayLeft.width !== w || overlayLeft.height !== h) {
      overlayLeft.width = w;
      overlayLeft.height = h;
    }
    ctxLeft.clearRect(0, 0, w, h);

    const vw = vidLeft.videoWidth || 640;
    const vh = vidLeft.videoHeight || 480;
    const scale = Math.min(w / vw, h / vh);
    const dw = vw * scale;
    const dh = vh * scale;
    const ox = (w - dw) * 0.5;
    const oy = (h - dh) * 0.5;

    if (!cekim) {
      const cx = ox + dw * 0.5;
      const cy = oy + dh * 0.5;
      ctxLeft.strokeStyle = "rgba(56, 189, 248, 0.7)";
      ctxLeft.lineWidth = 1.5;
      ctxLeft.beginPath();
      ctxLeft.moveTo(cx - 10, cy); ctxLeft.lineTo(cx + 10, cy);
      ctxLeft.moveTo(cx, cy - 10); ctxLeft.lineTo(cx, cy + 10);
      ctxLeft.stroke();
      if (latestState && latestState.center_depth_m > 0) {
        const txt = `${latestState.center_depth_m.toFixed(2)} m`;
        ctxLeft.font = "600 11px monospace";
        ctxLeft.fillStyle = "rgba(11,15,23,0.75)";
        ctxLeft.fillRect(cx + 8, cy - 18, ctxLeft.measureText(txt).width + 8, 16);
        ctxLeft.fillStyle = "#7dd3fc";
        ctxLeft.fillText(txt, cx + 12, cy - 6);
      }
    }

    if (!latestState || !latestState.tracks) return;
    for (const tr of latestState.tracks) {
      if (!gorunur(tr)) continue;
      const kat = katOf(tr);
      const col = RENK[kat];
      const x1 = ox + tr.nx1 * dw;
      const y1 = oy + tr.ny1 * dh;
      const bw = (tr.nx2 - tr.nx1) * dw;
      const bh = (tr.ny2 - tr.ny1) * dh;
      ctxLeft.strokeStyle = col;
      ctxLeft.lineWidth = cekim ? 3 : 2.2;
      ctxLeft.strokeRect(x1, y1, bw, bh);

      const iz = izler.get(tr.id);
      const hb = hizBilgi(iz);
      const dist = tr.has_depth ? ` · ${tr.distance_m.toFixed(1)} m` : "";
      const hiz = hb.hareketli ? ` · ${hb.hiz.toFixed(1)} m/s` : "";
      const tag = `#${tr.id} ${adOf(tr)} ${(tr.score * 100).toFixed(0)}%${dist}${hiz}`;
      const fs = cekim ? Math.min(19, Math.max(13, Math.round(dw * .022))) : 12;
      const etiketYuksekligi = fs + 8;
      ctxLeft.font = "bold " + fs + "px system-ui, sans-serif";
      const tw = ctxLeft.measureText(tag).width + 12;
      const tx = Math.max(0, Math.min(w - tw, x1));
      const ty = Math.max(etiketYuksekligi, y1);
      ctxLeft.fillStyle = col;
      ctxLeft.fillRect(tx, ty - etiketYuksekligi, tw, etiketYuksekligi);
      ctxLeft.fillStyle = "#fff";
      ctxLeft.fillText(tag, tx + 6, ty - 5);

      if (hb.hareketli) {
        const a = yansit(latestState, iz.pos), b = yansit(latestState, hb.p2);
        if (!a || !b) continue;
        const dx = (b[0]-a[0]) * dw, dy = (b[1]-a[1]) * dh;
        const uzunluk = Math.hypot(dx, dy);
        if (uzunluk < 7) continue;
        const k = Math.min(1, Math.min(dw, dh) * .23 / uzunluk);
        const mx = x1 + bw / 2, my = y1 + bh / 2;
        ctxLeft.strokeStyle = "#facc15";
        ctxLeft.lineWidth = 2.5;
        ok2B(ctxLeft, mx, my, mx + k*dx, my + k*dy);
      }
    }
  }

  // --- Çizim döngüsü ---
  function ciz() {
    requestAnimationFrame(ciz);
    const W = mapEl.clientWidth, H = mapEl.clientHeight;
    if (latestState && simdi() - stateTime > .5) akisiTemizle();
    drawOverlay2D();
    if (cekim || W < 10 || H < 10) return;
    if (gorunum === "ust") {
      ust.ciz({posArr, seenArr, keyArr, highWater, canliHarita, ttl: U.uTtl.value, now: simdi()});
      return;
    }
    const pr = renderer.getPixelRatio();
    if (renderer.domElement.width !== Math.floor(W * pr) || renderer.domElement.height !== Math.floor(H * pr)) {
      renderer.setSize(W, H);
    }
    U.uNow.value = simdi();
    takipGuncelle();
    controls.update();
    if (gorunum === "quad") {
      const hw = Math.floor(W / 2), hh = Math.floor(H / 2);
      renderer.setScissorTest(true);
      const parcalar = [["3d", 0, H - hh, hw, hh], ["xy", hw, H - hh, W - hw, hh], ["xz", 0, 0, hw, H - hh], ["yz", hw, 0, W - hw, H - hh]];
      for (const [v, x, y, w, h] of parcalar) {
        renderer.setViewport(x, y, w, h);
        renderer.setScissor(x, y, w, h);
        gorunumCiz(v, w, h, pr);
      }
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, W, H);
      etiketleriCiz(camera, 0, 0, hw, hh);
    } else {
      renderer.setViewport(0, 0, W, H);
      gorunumCiz(gorunum, W, H, pr);
      etiketleriCiz(gorunum === "3d" ? camera : ortho[gorunum], 0, 0, W, H);
    }
  }

  // --- Drone pozu ---
  let ilkPoz = true;
  function droneGuncelle(st) {
    const cp = st.mavlink.cam_pos_enu || [0, 0, 0];
    const R = st.mavlink.cam_R_enu || [1, 0, 0, 0, 0, 1, 0, -1, 0];
    droneGroup.position.copy(enuToThree(cp[0], cp[1], cp[2]));
    // Kamera optik ekseni -> Three.js (+X sağ, +Y yukarı, -Z ileri)
    const cx = new THREE.Vector3(R[0], R[6], -R[3]);
    const cy = new THREE.Vector3(-R[1], -R[7], R[4]);
    const cz = new THREE.Vector3(-R[2], -R[8], R[5]);
    qKamera.setFromRotationMatrix(new THREE.Matrix4().makeBasis(cx, cy, cz));
    // gövde = kamera * montaj^-1 (kamera gövdeye göre camera_pitch_deg kadar eğik vidalı)
    const qMontaj = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(st.camera_pitch_deg || 0));
    kameraGrubu.quaternion.copy(qMontaj);
    droneGroup.quaternion.copy(qKamera).multiply(qMontaj.clone().invert());
    const p = droneGroup.position;
    const a = stalkGeo.attributes.position;
    a.setXYZ(0, p.x, p.y, p.z);
    a.setXYZ(1, p.x, zeminY === null ? p.y - 1.2 : zeminY, p.z);
    a.needsUpdate = true;
    stalk.computeLineDistances();
    if (ilkPoz) {
      ilkPoz = false;
      kameraSifirla();
    }
  }

  // --- Durum yoklama ---
  let syncingInputs = false;
  let pollingState = false;
  let captureSeen = 0, stateTime = 0;
  let stateEpoch = null;
  function konumGecerli(st) {
    const m = st?.mavlink;
    return m?.connected && (m.pose_mode === "ekf" || (m.pose_mode === "vo" && m.vo_inlier > 0));
  }
  function akisiTemizle() {
    latestState = null;
    for (const iz of izler.values()) {
      hareket.sifirla(iz);
      for (const o of [iz.govde, iz.halka, iz.ok, iz.tahmin, iz.tahminCizgi, iz.izCizgi])
        o.visible = false;
    }
    ust.kesildi();
    droneGroup.visible = stalk.visible = cloud.visible = false;
    for (const id of ["stAge", "stAlt", "stCenter", "stDet", "stRpy", "stSde", "stYolo", "stYoloMs"])
      document.getElementById(id).textContent = "–";
    document.getElementById("targetsBody").replaceChildren();
    const arm = document.getElementById("pillArm");
    arm.textContent = "Uçuş verisi bekleniyor";
    arm.className = "pill warn";
    const p = document.getElementById("pillPose");
    p.textContent = "Konum bekleniyor";
    p.className = "pill warn";
    const d = document.getElementById("takipDurum");
    d.textContent = "Güncel görüntü bekleniyor";
    d.className = "bekle";
  }
  let sonTablo = 0;

  async function pollState() {
    if (pollingState) return;
    pollingState = true;
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 900);
    try {
      const resp = await fetch("/api/state", {signal: ctl.signal});
      if (!resp.ok) throw new Error(resp.status);
      const st = await resp.json();
      if (!(st.capture_s > 0) || !(st.age_ms >= -10 && st.age_ms < 450)) {
        akisiTemizle();
        document.getElementById("pillMode").textContent = "KARE BEKLENİYOR";
        document.getElementById("pillMode").className = "pill warn";
        return;
      }
      if (captureSeen !== st.capture_s) stateTime = simdi();
      if (st.capture_s < captureSeen || (stateEpoch !== null && st.reset_epoch !== stateEpoch)) {
        for (const iz of izler.values()) izSil(iz);
        izler.clear();
        clearCloud();
        knownEpoch = -1;
        ilkPoz = true;
      }
      captureSeen = st.capture_s;
      stateEpoch = st.reset_epoch;
      latestState = st;

      const modePill = document.getElementById("pillMode");
      modePill.textContent = (st.mode === "synthetic" ? "SENTETİK" : "CANLI") + ` · YOLOX-${String(st.model).toUpperCase()}`;
      modePill.className = "pill " + (st.mode === "synthetic" ? "warn" : "ok");

      const armPill = document.getElementById("pillArm");
      if (!st.mavlink.connected) {
        armPill.textContent = "MAVLink YOK";
        armPill.className = "pill";
      } else if (st.mavlink.armed) {
        armPill.textContent = `ARMED · ${st.mavlink.flight_mode}`;
        armPill.className = "pill danger";
      } else {
        armPill.textContent = `DISARMED · ${st.mavlink.flight_mode}`;
        armPill.className = "pill ok";
      }
      const pm = st.mavlink.pose_mode;
      const pozVar = konumGecerli(st);
      const posePill = document.getElementById("pillPose");
      posePill.textContent = pm === "ekf" ? "ArduPilot konumu" :
                            pozVar ? `Kamerayla konum · ${st.mavlink.vo_inlier} nokta` : "Konum bekleniyor";
      posePill.className = pozVar ? "pill ok" : "pill warn";
      const durumEl = document.getElementById("takipDurum");
      durumEl.textContent = cekim ? "Canlı nesne tespiti ve takibi · ID, sınıf ve güven" :
        !pozVar ? "2B takip açık · Konum, hız ve tahmin beklemede" :
        !st.depth_match ? "2B takip açık · Bu karede eşleşen derinlik yok" :
        "3B takip açık · 2 sn tahmin doğrulanmış harekette gösterilir";
      durumEl.className = cekim || (pozVar && st.depth_match) ? "" : "bekle";
      document.getElementById("stAge").textContent = `${Math.round(st.age_ms)} ms`;

      document.getElementById("stRpy").textContent =
        `${st.mavlink.roll_deg.toFixed(0)} / ${st.mavlink.pitch_deg.toFixed(0)} / ${st.mavlink.yaw_deg.toFixed(0)}°`;
      document.getElementById("stAlt").textContent = pm === "ekf" ? `${st.mavlink.rel_alt_m.toFixed(1)} m` : "–";
      document.getElementById("stSde").textContent = `${st.fps.sde.toFixed(0)} fps`;
      document.getElementById("stYolo").textContent = `${st.fps.yolo.toFixed(0)} fps`;
      document.getElementById("stYoloMs").textContent = `${st.yolo_ms.toFixed(0)} ms`;
      document.getElementById("stVox").textContent = slotByKey.size.toLocaleString("tr-TR");
      document.getElementById("stCenter").textContent = st.center_depth_m > 0 ? `${st.center_depth_m.toFixed(2)} m` : "-";

      document.getElementById("calibDetails").textContent =
        `${st.stereo_w}×${st.stereo_h} · kamera arası ${(st.baseline_m * 100).toFixed(1)} cm · ` +
        (st.calibrated ? "kalibreli" : (Math.abs(st.baseline_m - 0.04) > 0.0005 || Math.abs(st.disp_shift_px || 0) > 0.01
          ? "şerit metre ile mesafe kalibreli + otomatik hizalama" : "nominal kalibrasyon + otomatik hizalama"));
      document.getElementById("lblNear").textContent = `Uzak (${st.z_max_m.toFixed(0)} m)`;
      document.getElementById("lblFar").textContent = `Yakın (${st.z_min_m.toFixed(1)} m)`;

      syncingInputs = true;
      const ae = document.activeElement;
      if (ae !== document.getElementById("rngConf")) {
        document.getElementById("rngConf").value = st.min_conf;
        document.getElementById("valConf").textContent = st.min_conf;
      }
      if (ae !== document.getElementById("numZmax")) document.getElementById("numZmax").value = st.z_max_m;
      if (ae !== document.getElementById("numPitch")) document.getElementById("numPitch").value = st.camera_pitch_deg;
      if (ae !== document.getElementById("numBaseCm")) document.getElementById("numBaseCm").value = (st.baseline_m * 100).toFixed(1);
      if (ae !== document.getElementById("rngHits")) {
        document.getElementById("rngHits").value = st.voxel_min_hits;
        document.getElementById("valHits").textContent = st.voxel_min_hits;
      }
      syncingInputs = false;

      droneGroup.visible = stalk.visible = cloud.visible = pozVar;
      if (pozVar) droneGuncelle(st);
      izleriGuncelle(st);
      ust.durum(st);

      const gorunenler = (st.tracks || []).filter(gorunur);
      document.getElementById("stDet").textContent = gorunenler.length;

      const now = simdi();
      const tabloAcik = !document.getElementById("targetsWrap").classList.contains("collapsed");
      if (tabloAcik && now - sonTablo > 0.3) {
        sonTablo = now;
        document.getElementById("targetsBody").innerHTML = gorunenler.map((t) => {
          const hb = hizBilgi(izler.get(t.id));
          const w = izler.get(t.id)?.pos;
          return `<tr>
            <td>#${t.id}</td>
            <td style="color:${RENK[katOf(t)]}"><b>${guvenliMetin(adOf(t))}</b></td>
            <td>${(t.score * 100).toFixed(0)}%</td>
            <td>${t.has_depth ? `<b>${t.distance_m.toFixed(2)} m</b> ±${t.sigma_z_m.toFixed(2)}` : "-"}</td>
            <td>${w ? `${w[0].toFixed(1)}, ${w[1].toFixed(1)}, ${w[2].toFixed(1)}` : "-"}</td>
            <td>${hb.hareketli ? `<b>${hb.hiz.toFixed(2)} m/s</b>` : hb.durum === "duruyor" ? "Sabit" : "Belirsiz"}</td>
            <td>${hb.hareketli ? `${hb.yon.toFixed(0)}° ${yonAdi(hb.yon)}` : "-"}</td>
            <td>${hb.hareketli ? `${hb.p2[0].toFixed(1)}, ${hb.p2[1].toFixed(1)}` : "-"}</td>
          </tr>`;
        }).join("");
      }
    } catch (_) {
      akisiTemizle();
      document.getElementById("pillMode").textContent = "BAĞLANTI KESİLDİ";
      document.getElementById("pillMode").className = "pill danger";
    } finally {
      clearTimeout(timer);
      pollingState = false;
    }
  }

  // --- Nokta bulutu yoklama (ikili delta paketleri, MVX1) ---
  let pollingVoxels = false;
  let voxelRequest = 0;
  async function pollVoxels() {
    if (cekim || pollingVoxels || !konumGecerli(latestState)) return;
    const request = voxelRequest;
    pollingVoxels = true;
    try {
      const resp = await fetch(`/api/voxels?since=${lastSeq}&max=12000&live=${canliHarita ? 1 : 0}`);
      if (!resp.ok) return;
      const buf = await resp.arrayBuffer();
      if (request !== voxelRequest || buf.byteLength < 24) return;
      const dv = new DataView(buf);
      if (dv.getUint8(0) !== 0x4d || dv.getUint8(1) !== 0x56 || dv.getUint8(2) !== 0x58 || dv.getUint8(3) !== 0x31) return;

      const seq = dv.getUint32(4, true);
      const count = dv.getUint32(12, true);
      const epoch = dv.getUint32(16, true);
      const vs = dv.getFloat32(20, true);

      if (latestState?.reset_epoch !== epoch) return;
      if (epoch !== knownEpoch) {
        const ilk = knownEpoch === -1;
        knownEpoch = epoch;
        if (!ilk) {
          clearCloud();   // harita sıfırlandı: bir sonraki istek since=0 ile baştan alır
          return;
        }
      }
      const now = simdi();
      if (count > 0 && buf.byteLength >= 24 + count * 12) {
        let minSlot = MAX_POINTS, maxSlot = -1;
        for (let i = 0; i < count; ++i) {
          const off = 24 + i * 12;
          const ix = dv.getInt16(off, true);
          const iy = dv.getInt16(off + 2, true);
          const iz = dv.getInt16(off + 4, true);
          const key = ((ix + 32768) * 65536 + (iy + 32768)) * 65536 + (iz + 32768);
          let slot = slotByKey.get(key);
          if (slot === undefined) {
            if (freeSlots.length) slot = freeSlots.pop();
            else if (highWater < MAX_POINTS) slot = highWater++;
            else continue;
            slotByKey.set(key, slot);
            keyArr[slot] = key;
            posArr[slot * 3] = ix * vs;
            posArr[slot * 3 + 1] = iz * vs;
            posArr[slot * 3 + 2] = -iy * vs;
          }
          const p3 = slot * 3;
          colArr[p3] = dv.getUint8(off + 6) / 255;
          colArr[p3 + 1] = dv.getUint8(off + 7) / 255;
          colArr[p3 + 2] = dv.getUint8(off + 8) / 255;
          seenArr[slot] = now;
          if (slot < minSlot) minSlot = slot;
          if (slot > maxSlot) maxSlot = slot;
        }
        if (maxSlot >= 0) {
          cloudGeo.setDrawRange(0, highWater);
          posAttr.updateRange.offset = colAttr.updateRange.offset = minSlot * 3;
          posAttr.updateRange.count = colAttr.updateRange.count = (maxSlot - minSlot + 1) * 3;
          seenAttr.updateRange.offset = minSlot;
          seenAttr.updateRange.count = maxSlot - minSlot + 1;
          posAttr.needsUpdate = colAttr.needsUpdate = seenAttr.needsUpdate = true;
        }
      }
      if (seq > lastSeq) lastSeq = seq;
    } catch (_) {
    } finally {
      pollingVoxels = false;
    }
  }

  // --- Kontroller ---
  async function postConfig(obj) {
    if (syncingInputs) return;
    await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(obj)
    }).catch(() => {});
  }

  document.querySelectorAll(".chip[data-cat]").forEach((b) => {
    const k = b.getAttribute("data-cat");
    b.classList.toggle("on", !!katAcik[k]);
    b.addEventListener("click", () => {
      katAcik[k] = !katAcik[k];
      b.classList.toggle("on", katAcik[k]);
      try { localStorage.setItem("idrak-kat", JSON.stringify(katAcik)); } catch (_) {}
    });
  });

  document.getElementById("btnMapMode").addEventListener("click", (e) => {
    canliHarita = !canliHarita;
    clearCloud();
    U.uLive.value = canliHarita ? 1 : 0;
    e.target.textContent = canliHarita ? "Harita: Canlı" : "Harita: Birikimli";
  });
  document.getElementById("btnColorMode").addEventListener("click", (e) => {
    U.uMode.value = U.uMode.value > 0.5 ? 0 : 1;
    const yukseklik = U.uMode.value < 0.5;
    e.target.textContent = yukseklik ? "Renk: Yükseklik" : "Renk: Kamera";
    document.getElementById("legendColor").textContent = yukseklik
      ? "Nokta rengi: yükseklik (mavi alçak → kırmızı yüksek)"
      : "Nokta rengi: kameranın gördüğü renk";
  });

  document.getElementById("rngConf").addEventListener("input", (e) => {
    document.getElementById("valConf").textContent = e.target.value;
    postConfig({ min_conf: Number(e.target.value) });
  });
  document.getElementById("numZmax").addEventListener("change", (e) => postConfig({ z_max_m: Number(e.target.value) }));
  document.getElementById("numPitch").addEventListener("change", (e) => postConfig({ camera_pitch_deg: Number(e.target.value) }));
  document.getElementById("numBaseCm").addEventListener("change", (e) => postConfig({ baseline_m: Number(e.target.value) / 100.0 }));
  document.getElementById("rngHits").addEventListener("input", (e) => {
    document.getElementById("valHits").textContent = e.target.value;
    postConfig({ voxel_min_hits: Number(e.target.value) });
  });
  document.getElementById("rngPtSize").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    document.getElementById("valPtSize").textContent = v.toFixed(2);
    U.uSize.value = v;
  });

  document.getElementById("btnResetMap").addEventListener("click", async () => {
    await fetch("/api/map/reset", { method: "POST" }).catch(() => {});
    clearCloud();
  });
  document.getElementById("btnToggleTable").addEventListener("click", () => {
    document.getElementById("targetsWrap").classList.toggle("collapsed");
  });
  document.getElementById("btnAdvanced").addEventListener("click", (e) => {
    const row = document.getElementById("advancedRow");
    row.classList.toggle("hidden");
    e.target.textContent = row.classList.contains("hidden") ? "Gelişmiş ▾" : "Gelişmiş ▴";
  });

  document.querySelectorAll("button[data-view]").forEach((b) => {
    b.addEventListener("click", () => gorunumSec(b.getAttribute("data-view")));
  });
  document.getElementById("btnFollow").addEventListener("click", (e) => {
    takip = !takip;
    if (takip) orthoElle = false;
    ust.takipEt(takip);
    e.target.classList.toggle("active", takip);
  });

  const wsEl = document.getElementById("workspace");
  document.querySelectorAll("button[data-max]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cls = btn.getAttribute("data-max");
      const active = wsEl.classList.contains(cls);
      wsEl.classList.remove("max-left-cam", "max-depth", "max-map");
      document.querySelectorAll("button[data-max]").forEach((b) => { b.textContent = "Büyüt"; });
      if (!active) {
        wsEl.classList.add(cls);
        btn.textContent = "Küçült";
      }
    });
  });

  // --- Şerit metre ile mesafe kalibrasyonu ---
  // Model: ölçülen paralaks d = k / Z + o  (k = fx * etkin taban, o = kameraların paralel olmamasından sabit kayma)
  // 2+ ölçümden k ve o bulunur; sağ görüntü o kadar kaydırılır (donanım SDE düzeltilmiş paralaks üretir), taban = k / fx.
  const olcumler = [];
  let olcumAliniyor = false;
  const kalibSonuc = (t) => { document.getElementById("kalibSonuc").textContent = t; };
  function kalibListe() {
    document.getElementById("kalibListe").textContent = olcumler.length
      ? olcumler.map((m, i) => `${i + 1}) ${m.z.toFixed(2)} m → ölçülen ${m.zOlc.toFixed(2)} m`).join("   ")
      : "ölçüm yok";
  }
  async function kalibGonder(obj) {
    await fetch("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(obj) }).catch(() => {});
  }
  document.getElementById("btnKalib").addEventListener("click", () => {
    document.getElementById("kalibRow").classList.toggle("hidden");
  });
  document.getElementById("btnOlcumEkle").addEventListener("click", async () => {
    const z = Number(document.getElementById("numGercek").value);
    if (!(z >= 0.5 && z <= 10)) { kalibSonuc("0,5 ile 10 m arası gerçek bir mesafe yaz."); return; }
    if (olcumAliniyor) return;
    olcumAliniyor = true;
    kalibSonuc("Ölçülüyor, drone'u 2 saniye sabit tut...");
    const ds = [], zs = [];
    const t0 = performance.now();
    while (performance.now() - t0 < 2000) {
      const st = latestState;
      if (st && st.center_depth_m > 0) {
        ds.push(st.fx * st.baseline_m / st.center_depth_m);
        zs.push(st.center_depth_m);
      }
      await new Promise((r) => setTimeout(r, 120));
    }
    olcumAliniyor = false;
    if (ds.length < 8) {
      kalibSonuc("Artı işaretinde derinlik yok. Desenli bir yüzey dene (kapı, kutu, poster); düz beyaz duvar zor.");
      return;
    }
    ds.sort((a, b) => a - b);
    zs.sort((a, b) => a - b);
    olcumler.push({ z, d: ds[ds.length >> 1], zOlc: zs[zs.length >> 1] });
    kalibListe();
    kalibSonuc(olcumler.length < 2 ? "Bir ölçüm daha ekle (farklı mesafede), sonra Uygula." : "Hazır: Uygula'ya bas (istersen bir ölçüm daha ekle).");
  });
  document.getElementById("btnKalibUygula").addEventListener("click", async () => {
    const st = latestState;
    if (!st || olcumler.length === 0) { kalibSonuc("Önce ölçüm ekle."); return; }
    const fx = st.fx;
    let k, o;
    if (olcumler.length === 1) {
      k = fx * 0.04;                       // tek ölçüm: fiziksel 4 cm tabanı varsay, sadece kaymayı bul
      o = olcumler[0].d - k / olcumler[0].z;
    } else {
      let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (const m of olcumler) { const x = 1 / m.z; ++n; sx += x; sy += m.d; sxx += x * x; sxy += x * m.d; }
      const den = n * sxx - sx * sx;
      if (Math.abs(den) < 1e-6) { kalibSonuc("Ölçümler çok yakın mesafelerde; biri yakın biri uzak olsun."); return; }
      k = (n * sxy - sx * sy) / den;
      o = (sy - k * sx) / n;
    }
    const B = k / fx;
    if (!(B > 0.02 && B < 0.08) || Math.abs(o) > 15) {
      kalibSonuc(`Sonuç mantıksız (taban ${(B * 100).toFixed(1)} cm, kayma ${o.toFixed(1)} px). Ölçümleri tekrarla.`);
      return;
    }
    await kalibGonder({ disp_shift_px: o, baseline_m: B, kalibre_kaydet: true });
    olcumler.length = 0;
    kalibListe();
    kalibSonuc(`Uygulandı ve kaydedildi: kayma ${o >= 0 ? "+" : ""}${o.toFixed(2)} px, etkin kamera arası ${(B * 100).toFixed(2)} cm. Bir ölçümle kontrol edebilirsin.`);
  });
  document.getElementById("btnKalibTemizle").addEventListener("click", () => {
    olcumler.length = 0;
    kalibListe();
    kalibSonuc("");
  });
  document.getElementById("btnKalibGeri").addEventListener("click", async () => {
    const st = latestState;
    if (!st) return;
    await kalibGonder({ disp_shift_px: -(st.disp_shift_px || 0), baseline_m: 0.04, kalibre_kaydet: true });
    olcumler.length = 0;
    kalibListe();
    kalibSonuc("Bu oturumdaki kalibrasyon geri alındı (kamera arası 4 cm).");
  });

  // --- Başlat ---
  document.getElementById("lnkLensTest").href = `http://${window.location.hostname}:8091`;
  gorunumSec("ust");
  if (cekim) {
    document.getElementById("app").classList.add("cekim");
    const link = document.getElementById("cekimBaglantisi");
    link.href = "/";
    link.textContent = "Haritaya dön";
  }
  startWhepPlayer(vidLeft, document.getElementById("badgeLeft"), "stereo_left");
  if (!cekim) startWhepPlayer(document.getElementById("vidDepth"), document.getElementById("badgeDepth"), "stereo_depth");
  setInterval(pollState, 125);
  setInterval(pollVoxels, 150);
  setInterval(sweep, 1000);
  setInterval(zeminTahmini, 1500);
  pollState();
  pollVoxels();
  ciz();
})();
