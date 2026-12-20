'use strict';
/* WireGuardia — panel logic. Data arrives once per second from the /events (SSE) stream. */
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const num = n => (n ?? 0).toLocaleString('en-GB');
const fmtBytes = b => b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB' : b >= 1e3 ? (b / 1e3).toFixed(1) + ' KB' : b + ' B';
const clock = t => new Date(t * 1000).toLocaleTimeString('en-GB', {hour12: false});
const duration = s => s < 3600 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min`;
const ago = s => s < 5 ? 'just now' : s < 60 ? `${Math.round(s)} s ago` : s < 3600 ? `${Math.round(s / 60)} min ago` : `${(s / 3600).toFixed(1)} h ago`;
const pct = v => `${Math.round(v * 100)}%`;
const TCP_FLAGS = f => [[2, 'S'], [16, 'A'], [1, 'F'], [4, 'R'], [8, 'P'], [32, 'U']].filter(([b]) => f & b).map(([, c]) => c).join('');

/* class metadata: model class id -> display name, severity, description */
const CLASSES = {
  normal: {sev: 'normal', name: 'Normal', desc: 'Ordinary traffic'},
  port_scan: {sev: 'medium', name: 'Port scan', desc: 'Open port / service or live host discovery (SYN, connect, UDP, FIN/NULL/XMAS, ARP)'},
  syn_flood: {sev: 'high', name: 'SYN flood', desc: 'Denial of service with half-open TCP connections'},
  udp_flood: {sev: 'high', name: 'UDP flood', desc: 'Bandwidth / service exhaustion with high-rate UDP'},
  icmp_flood: {sev: 'high', name: 'ICMP flood', desc: 'Denial of service with high-rate ping'},
  brute_force: {sev: 'high', name: 'Brute force', desc: 'Many short sessions to the same service (password guessing pattern)'},
};
const SEV_NAME = {high: 'HIGH', medium: 'MEDIUM', normal: 'NORMAL', gray: '–'};
const cls = l => CLASSES[l] || {sev: 'gray', name: l === 'unscored' ? 'Pending' : (l || '–'), desc: 'Not enough history for the model yet'};
const knownClasses = () => classes.length > 1 ? classes : Object.keys(CLASSES);   // rules fallback reports no class list
const isAttack = l => !!CLASSES[l] && l !== 'normal';
const sevTag = l => { const s = cls(l).sev; return `<span class="tag t-${s}">${SEV_NAME[s]}</span>`; };
const typeCell = l => { const c = cls(l); return `<span class="sev s-${c.sev}"></span>${esc(c.name)}`; };
const verdictTag = r => { const c = cls(r.label); return `<span class="tag t-${c.sev}">${esc(c.name.toUpperCase())}</span>`; };

let classes = [];                      // model class order (same order as the probability vector)
const probBar = p => !p ? '' : `<span class="probs" title="${esc(p.map((v, i) => `${cls(classes[i]).name}: ${(v * 100).toFixed(1)}%`).join('\n'))}">` +
  p.map((v, i) => `<i class="c-${i}" style="width:${(v * 100).toFixed(1)}%"></i>`).join('') + '</span>';

/* ---------- navigation ---------- */
let view = 'overview';
function go(name) {
  view = name;
  document.querySelectorAll('[data-view]').forEach(s => s.classList.toggle('hidden', s.dataset.view !== name));
  document.querySelectorAll('.side a[data-go]').forEach(a => a.classList.toggle('selected', a.dataset.go === name));
  history.replaceState(null, '', '#' + name);
  if (name === 'recording') loadRecordings();
  if (last) render(last);
}
document.querySelectorAll('[data-go]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); go(a.dataset.go); }));

/* ---------- alert inbox (same IP + same type, alerts less than 30 s apart form one entry) ---------- */
const MERGE_S = 30;
const groups = [];                     // {key, label, ip, first, last, n, peak, probs, why}
const acked = new Set(JSON.parse(localStorage.getItem('t3_acked') || '[]'));
const saveAcked = () => localStorage.setItem('t3_acked', JSON.stringify([...acked].slice(-1000)));
let tab = 'open', selectedKey = null;

let lastAlertId = -1;
function addAlert(a) {
  if (a.id <= lastAlertId) return;     // after a reconnect the server resends recent alerts
  lastAlertId = a.id;
  let g = groups.find(x => x.label === a.label && x.ip === a.ip && a.t - x.last <= MERGE_S);
  if (!g) {
    g = {key: `${a.label}|${a.ip}|${a.t}`, label: a.label, ip: a.ip, first: a.t, last: a.t, n: 0, peak: 0};
    groups.push(g);
    if (groups.length > 500) groups.shift();
  }
  g.last = a.t; g.n++; g.why = a.why;
  if (a.conf >= g.peak) { g.peak = a.conf; g.probs = a.probs; }
}

/* ---------- rendering ---------- */
let last = null, now = 0, packetsPaused = false, protoFilter = '';

function render(s) {
  last = s;
  const h = s.history, lastWin = h[h.length - 1] || {pkts: 0, bytes: 0};
  now = lastWin.t || now;
  const m = s.model || {};
  classes = m.classes || classes;
  const active = groups.filter(g => now - g.last <= 60);

  // top bar (always)
  $('tConn').className = 'dot ' + (s.error ? 'warn' : 'live');
  $('tSource').textContent = s.source;
  $('tTraffic').textContent = `${(lastWin.bytes * 8 / 1e6).toFixed(2)} Mbit/s`;
  Charts.spark($('tSpark'), h.slice(-60).map(r => r.pkts), '#3fb6a8');
  $('tAlerts').textContent = active.length;
  $('tAlerts').classList.toggle('on', active.length > 0);
  $('tModel').textContent = m.backend ? `${m.backend.startsWith('TIDL') ? 'TIDL · C7x' : m.backend.split(' ')[0]} · ${m.latency_mean_ms} ms` : '–';
  const z = (s.thermal && s.thermal.now.zones) || [];
  if (z.length) {
    const t = Math.max(...z.map(a => a.c));
    $('tTemp').innerHTML = `<span class="${t >= 85 ? 'txt-crit' : t >= 70 ? 'txt-warn' : ''}">${t.toFixed(1)} °C</span>`;
  }
  $('sUptime').textContent = duration(s.uptime);
  const openCount = groups.filter(g => !acked.has(g.key)).length;
  $('nAlerts').textContent = openCount; $('nAlerts').classList.toggle('on', openCount > 0);
  $('nDevices').textContent = s.ips.length;
  const err = s.error || m.error;
  $('errorBanner').classList.toggle('hidden', !err); $('errorBanner').textContent = err || '';

  if (view === 'overview') renderOverview(s, h, lastWin, m, active);
  else if (view === 'alerts') renderAlerts();
  else if (view === 'devices') renderDevices(s);
  else if (view === 'packets') renderPackets(s);
  else if (view === 'recording') renderRecording(s);
  else if (view === 'system') renderSystem(s, m);
}

function renderOverview(s, h, lastWin, m, active) {
  $('ovSub').textContent = `${s.source} · ${num(s.totals.pkts)} packets, ${fmtBytes(s.totals.bytes)} processed`;
  $('kPps').textContent = num(lastWin.pkts);
  $('kBw').textContent = (lastWin.bytes * 8 / 1e6).toFixed(2) + ' Mb/s';
  $('kTotal').textContent = 'total ' + fmtBytes(s.totals.bytes);
  $('kHosts').textContent = s.ips.length;
  $('kAlerts').textContent = active.length;
  $('kAlerts').style.color = active.length ? '#ff8a8e' : '';
  $('kAlertsSub').textContent = active.length ? [...new Set(active.map(g => cls(g.label).name))].join(', ') : 'last 60 s · clear';
  $('kLat').textContent = m.latency_mean_ms != null ? m.latency_mean_ms + ' ms' : '–';
  $('kLatSub').textContent = m.latency_p95_ms != null ? `p95 ${m.latency_p95_ms} ms` : '';
  $('kInf').textContent = num(m.inferences);
  $('kBackend').textContent = m.backend || '';

  Charts.line($('ovTraffic'), 210, h.map(r => r.t), [{v: h.map(r => r.pkts), color: '#3fb6a8', fill: 'rgba(63,182,168,.10)'}],
              {marks: h.map(r => r.alerts > 0)});

  const summary = {};
  for (const g of groups.filter(g => now - g.last <= 600)) {
    const o = summary[g.label] ||= {ips: new Set(), n: 0, last: 0};
    o.ips.add(g.ip); o.n += g.n; o.last = Math.max(o.last, g.last);
  }
  const rows = Object.entries(summary).sort((a, b) => b[1].last - a[1].last);
  $('ovSummary').innerHTML = rows.length ? rows.map(([l, o]) =>
    `<tr><td>${typeCell(l)}</td><td>${sevTag(l)}</td><td class="n mono">${o.ips.size}</td><td class="n mono">${o.n}</td><td class="n muted">${ago(now - o.last)}</td></tr>`).join('')
    : '<tr><td colspan="5" class="empty">No threats in the last 10 minutes.</td></tr>';

  const recent = groups.slice(-8).reverse();
  $('ovRecent').innerHTML = recent.length ? recent.map(g =>
    `<tr><td class="mono">${clock(g.last)}</td><td>${typeCell(g.label)}</td><td class="mono">${esc(g.ip)}</td><td class="n mono">${pct(g.peak)}</td></tr>`).join('')
    : '<tr><td colspan="4" class="empty">No alerts.</td></tr>';

  $('ovTop').innerHTML = s.ips.length ? s.ips.slice(0, 8).map(r =>
    `<tr class="${isAttack(r.label) ? 'attack' : ''}"><td class="mono">${esc(r.ip)}</td><td class="n mono">${num(r.pkts)}</td><td class="n mono">${fmtBytes(r.bytes)}</td>
      <td class="n mono">${r.uniq_dst_ports}</td><td>${verdictTag(r)}</td></tr>`).join('')
    : '<tr><td colspan="5" class="empty">No traffic.</td></tr>';
}

function renderAlerts() {
  const open = groups.filter(g => !acked.has(g.key)), done = groups.filter(g => acked.has(g.key));
  $('alNOpen').textContent = open.length; $('alNAcked').textContent = done.length; $('alNAll').textContent = groups.length;
  const list = (tab === 'open' ? open : tab === 'acked' ? done : groups).slice().reverse();
  $('alList').innerHTML = list.length ? list.map(g => {
    const ongoing = now - g.last <= 5, ok = acked.has(g.key);
    const status = ongoing ? '<span class="dot alarm"></span> <span class="muted">ongoing</span>'
                           : ok ? '<span class="muted">acknowledged</span>' : '<span class="muted">ended</span>';
    return `<tr class="clickable ${selectedKey === g.key ? 'selected' : ''} ${ok ? 'acked' : ''}" data-key="${esc(g.key)}">
      <td>${status}</td><td>${sevTag(g.label)}</td><td>${typeCell(g.label)}</td><td class="mono">${esc(g.ip)}</td>
      <td class="mono">${clock(g.first)}</td><td class="mono">${clock(g.last)}</td><td class="n mono">${g.n}</td>
      <td class="n mono">${pct(g.peak)}</td>
      <td class="right">${ok ? '' : `<button class="btn" data-ack="${esc(g.key)}" type="button">Acknowledge</button>`}</td></tr>`;
  }).join('') : `<tr><td colspan="9" class="empty">${tab === 'open' ? 'No open alerts.' : 'Nothing here.'}</td></tr>`;
  renderDetail();
}

function renderDetail() {
  const g = groups.find(x => x.key === selectedKey), box = $('alDetail');
  if (!g) { box.innerHTML = '<div class="panel-head"><h2>Alert details</h2></div><div class="empty">Select an alert from the list to see its details.</div>'; return; }
  const c = cls(g.label), span = Math.max(1, Math.round(g.last - g.first + 1));
  const ip = last && last.ips.find(r => r.ip === g.ip);
  box.innerHTML = `<div class="panel-head"><h2>${esc(c.name)} · <span class="mono">${esc(g.ip)}</span></h2><div class="extra">${sevTag(g.label)}</div></div>
    <div class="detail"><div><div class="kv">
      <span>Type</span><span>${esc(c.name)} — ${esc(c.desc)}</span>
      <span>Source IP</span><span class="mono">${esc(g.ip)}</span>
      <span>First / last seen</span><span class="mono">${clock(g.first)} → ${clock(g.last)} (${span} s)</span>
      <span>Alerting windows</span><span class="mono">${g.n}</span>
      <span>Peak confidence</span><span class="mono">${(g.peak * 100).toFixed(1)}%</span>
      <span>Current verdict</span><span>${ip ? verdictTag(ip) + ` <span class="muted mono">${pct(ip.conf || 0)}</span>` : '<span class="muted">no traffic from this IP in the last window</span>'}</span>
      <span>Latest features</span><span class="mono muted" style="white-space:normal">${esc(g.why || '')}</span>
    </div></div>
    <div><div class="muted" style="margin-bottom:8px; font-size:11.5px">Model class probabilities (peak-confidence window)</div>
      <div class="prob-list">${(g.probs || []).map((v, i) => `<div class="prob-row"><span>${esc(cls(classes[i]).name)}</span>
        <div class="track"><i class="c-${i}" style="width:${(v * 100).toFixed(1)}%"></i></div><span class="mono right">${(v * 100).toFixed(1)}%</span></div>`).join('')}</div></div></div>`;
}

$('alList').addEventListener('click', e => {
  const b = e.target.closest('[data-ack]');
  if (b) { acked.add(b.dataset.ack); saveAcked(); renderAlerts(); return; }
  const tr = e.target.closest('tr[data-key]');
  if (tr) { selectedKey = tr.dataset.key; renderAlerts(); }
});
$('alTabs').addEventListener('click', e => {
  const b = e.target.closest('button[data-tab]'); if (!b) return;
  tab = b.dataset.tab;
  $('alTabs').querySelectorAll('button').forEach(x => x.classList.toggle('selected', x === b));
  renderAlerts();
});
$('alAckAll').addEventListener('click', () => {
  groups.filter(g => now - g.last > 5).forEach(g => acked.add(g.key));   // ongoing alerts stay open
  saveAcked(); renderAlerts();
});

function renderDevices(s) {
  const f = $('devFilter').value.trim();
  $('devLegend').innerHTML = knownClasses().map((c, i) => `<span><i class="c-${i}"></i>${esc(cls(c).name)}</span>`).join('');
  const l = s.ips.filter(r => !f || r.ip.includes(f));
  $('devList').innerHTML = l.length ? l.map(r => `<tr class="${isAttack(r.label) ? 'attack' : ''}">
    <td class="mono">${esc(r.ip)}</td><td>${verdictTag(r)}</td><td class="n mono">${pct(r.conf || 0)}</td><td>${probBar(r.probs)}</td>
    <td class="n mono">${num(r.pkts)}</td><td class="n mono">${fmtBytes(r.bytes)}</td><td class="n mono">${r.uniq_dst_ips}</td>
    <td class="n mono">${r.uniq_dst_ports}</td><td class="n mono">${r.syn}</td><td class="n mono">${r.rst_in}</td>
    <td class="n mono">${r.icmp_echo_req ?? 0}/${r.icmp_echo_rep ?? 0}</td><td class="n mono">${r.arp ?? 0}</td></tr>`).join('')
    : '<tr><td colspan="12" class="empty">No traffic.</td></tr>';
}
$('devFilter').addEventListener('input', () => last && renderDevices(last));

function renderPackets(s) {
  if (packetsPaused) return;
  const l = s.packets.slice().reverse().filter(p => !protoFilter || p[1] === protoFilter);
  const ep = (h, port) => esc(h) + (port ? ':' + port : '');
  $('pkList').innerHTML = l.length ? l.map(([t, pr, src, sp, dst, dp, fl, len]) =>
    `<tr><td>${clock(t)}.${String(Math.round((t % 1) * 1000)).padStart(3, '0')}</td><td>${esc(pr)}</td><td>${ep(src, sp)}</td><td>${ep(dst, dp)}</td>
      <td>${pr === 'TCP' ? TCP_FLAGS(fl) : ''}</td><td class="n">${len}</td></tr>`).join('')
    : '<tr><td colspan="6" class="empty">No packets.</td></tr>';
}
$('pkChips').addEventListener('click', e => {
  const b = e.target.closest('.chip'); if (!b) return;
  protoFilter = b.dataset.proto;
  $('pkChips').querySelectorAll('.chip').forEach(x => x.classList.toggle('selected', x === b));
  if (last) renderPackets(last);
});
$('pkPause').addEventListener('click', () => { packetsPaused = !packetsPaused; $('pkPause').textContent = packetsPaused ? 'Resume' : 'Pause'; });

/* ---------- data capture ---------- */
let recording = false;
function renderRecording(s) {
  const r = s.recording, st = $('recStatus'), b = $('recBtn');
  recording = !!r;
  b.textContent = r ? 'Stop recording' : 'Start recording';
  b.classList.toggle('active', !!r);
  st.classList.toggle('active', !!r);
  if (r) st.innerHTML = `<span class="dot alarm"></span> Recording: <b>${esc(r.label)}</b> · ${r.secs} s · ${num(r.count)} packets · <span class="mono">${esc(r.file)}</span>`;
}
async function postJSON(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  if (r.status === 401) { location.replace('/login'); throw new Error('session'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.status);
  return j;
}
async function loadRecordings() {
  const r = await fetch('/api/recordings');
  if (r.status === 401) { location.replace('/login'); return; }
  const l = await r.json();
  $('recList').innerHTML = l.length ? l.map(k => `<tr><td class="mono">${esc(k.file)}</td><td>${esc(k.label)}</td><td class="n mono">${fmtBytes(k.size)}</td></tr>`).join('')
    : '<tr><td colspan="3" class="empty">No recordings.</td></tr>';
}
$('recLabel').addEventListener('change', () => $('recCustom').classList.toggle('hidden', $('recLabel').value !== '__custom'));
$('recBtn').addEventListener('click', async () => {
  try {
    if (recording) {
      const r = await postJSON('/api/record/stop');
      $('recStatus').textContent = `Saved: ${r.file} (${num(r.count)} packets)`;
    } else {
      let label = $('recLabel').value;
      if (label === '__custom') label = $('recCustom').value.trim().toLowerCase();
      await postJSON('/api/record/start', {label});
    }
  } catch (err) { if (err.message !== 'session') $('recStatus').textContent = 'Error: ' + err.message; }
  loadRecordings();
});

/* ---------- system ---------- */
const heat = c => c >= 85 ? 'crit' : c >= 70 ? 'warn' : 'ok';
const ZONE_COLORS = ['#3fb6a8', '#e3a008', '#a855f7', '#3b82f6'];
function renderSystem(s, m) {
  const tidl = (m.backend || '').startsWith('TIDL');
  $('sysModel').innerHTML = `
    <span>Runs on</span><span class="${tidl ? 'txt-ok' : 'txt-warn'}">${esc(m.backend || '–')}</span>
    <span>Architecture</span><span>1D CNN · 5 conv blocks · 96 channels · 8-bit</span>
    <span>Input</span><span class="mono">23 features × last 10 s, per source IP</span>
    <span>Inferences</span><span class="mono">${num(m.inferences)}</span>
    <span>Latency mean / p95</span><span class="mono">${m.latency_mean_ms ?? '–'} / ${m.latency_p95_ms ?? '–'} ms</span>
    <span>Alert threshold</span><span class="mono">${pct(m.threshold || 0)} class probability</span>
    <span>Status</span><span>${m.error ? `<span class="txt-crit">${esc(m.error)}</span>` : '<span class="txt-ok">healthy</span>'}</span>`;
  $('sysClasses').innerHTML = knownClasses().map(c => `<tr><td>${typeCell(c)}</td><td>${sevTag(c)}</td><td class="muted" style="white-space:normal">${esc(cls(c).desc)}</td></tr>`).join('');
  const th = s.thermal || {now: {zones: []}, history: []}, z = th.now.zones;
  if (!z.length) return;
  Charts.line($('sysChart'), 190, th.history.map(r => r[0]),
              z.map((_, i) => ({v: th.history.map(r => r[1][i] ?? null), color: ZONE_COLORS[i % 4]})),
              {auto: true, format: v => v.toFixed(0) + '°'});
  $('sysLegend').innerHTML = z.map((b, i) => `<span><i style="background:${ZONE_COLORS[i % 4]}"></i>${esc(b.name)}</span>`).join('');
  let html = z.map(b => `<div class="zone"><span>${esc(b.name)}</span>
      <div class="track"><i class="heat-${heat(b.c)}" style="width:${b.crit ? Math.min(100, 100 * b.c / b.crit) : 0}%"></i></div>
      <span class="mono right txt-${heat(b.c)}">${b.c.toFixed(1)} °C</span></div>`).join('');
  if (th.now.fan != null) html += `<div class="zone"><span>Fan</span><div class="track"><i style="width:${th.now.fan}%; background:#3fb6a8"></i></div><span class="mono right">${th.now.fan}%</span></div>`;
  $('sysZones').innerHTML = html;
  const k = z.find(b => b.crit);
  $('sysCrit').textContent = k ? `critical at ${k.crit.toFixed(0)} °C` : '';
}

/* ---------- session, clock, connection ---------- */
$('logout').addEventListener('click', async () => {
  await fetch('/api/logout', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'}).catch(() => {});
  location.replace('/login');
});
setInterval(() => { $('tClock').textContent = new Date().toLocaleTimeString('en-GB', {hour12: false}); }, 1000);

async function start() {
  const r = await fetch('/api/me').catch(() => null);
  if (r && r.status === 401) { location.replace('/login'); return; }
  if (r && r.ok) { const j = await r.json(); $('tUser').textContent = j.user; $('logout').classList.toggle('hidden', !j.login_required); }
  const initial = (location.hash || '').slice(1);
  if (document.querySelector(`[data-view="${initial}"]`)) go(initial);
  connect();
}
function connect() {
  const es = new EventSource('/events');
  es.onmessage = e => { const s = JSON.parse(e.data); s.alerts.forEach(addAlert); render(s); };
  es.onerror = async () => {
    $('tConn').className = 'dot'; $('tSource').textContent = 'connection lost…';
    es.close();
    const r = await fetch('/api/me').catch(() => null);      // session expired -> back to sign-in
    if (r && r.status === 401) { location.replace('/login'); return; }
    setTimeout(connect, 2000);
  };
}
window.addEventListener('resize', () => last && render(last));
start();
