'use strict';
/* Small dependency-free line chart renderer (the panel works offline). */
const Charts = (() => {
  const COLOR = {grid: '#1c242e', text: '#6b7684'};

  function prepare(canvas, H) {
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth || canvas.width;
    canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = H + 'px';
    const g = canvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    return [g, W];
  }

  const clock = t => new Date(t * 1000).toLocaleTimeString('en-GB', {hour12: false});

  /* series: [{v:[...], color, fill}]  xs: timestamps (s)  o: {N, auto, format, marks:[bool], min} */
  function line(canvas, H, xs, series, o = {}) {
    const [g, W] = prepare(canvas, H);
    const p = {l: 46, r: 8, t: 8, b: 20}, pw = W - p.l - p.r, ph = H - p.t - p.b;
    const all = series.flatMap(s => s.v).filter(v => v != null);
    let lo = 0, hi = Math.max(o.min || 10, ...all) * 1.12;
    if (o.auto && all.length) {
      lo = Math.floor(Math.min(...all) - 2); hi = Math.ceil(Math.max(...all) + 2);
      if (hi - lo < 8) hi = lo + 8;
    }
    const format = o.format || (v => Math.round(v).toLocaleString('en-GB'));
    g.font = '10.5px ui-monospace, Consolas, monospace'; g.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = Math.round(p.t + ph - ph * i / 4) + .5;
      g.strokeStyle = COLOR.grid; g.beginPath(); g.moveTo(p.l, y); g.lineTo(W - p.r, y); g.stroke();
      g.fillStyle = COLOR.text; g.fillText(format(lo + (hi - lo) * i / 4), 4, y + 3);
    }
    if (!xs.length) return;
    const N = o.N || 120, x = i => p.l + pw * (i + (N - xs.length)) / (N - 1);
    const y = v => p.t + ph - ph * (v - lo) / (hi - lo);
    if (o.marks) {                                // seconds with alerts: vertical red band
      g.fillStyle = 'rgba(229,72,77,.16)';
      const w = Math.max(2, pw / N);
      o.marks.forEach((m, i) => { if (m) g.fillRect(x(i) - w / 2, p.t, w, ph); });
    }
    for (const s of series) {
      g.beginPath(); let started = false;
      s.v.forEach((v, i) => { if (v == null) return; started ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v)); started = true; });
      g.strokeStyle = s.color; g.lineWidth = 1.5; g.stroke();
      if (s.fill && started) {
        g.lineTo(x(xs.length - 1), p.t + ph); g.lineTo(x(0), p.t + ph); g.closePath();
        g.fillStyle = s.fill; g.fill();
      }
    }
    g.fillStyle = COLOR.text;
    const last = clock(xs[xs.length - 1]), lastW = g.measureText(last).width, lastX = W - p.r - lastW;
    g.fillText(last, lastX, H - 5);
    const first = clock(xs[0]), firstX = Math.max(p.l, x(0));
    if (firstX + g.measureText(first).width + 12 < lastX) g.fillText(first, firstX, H - 5);
  }

  function spark(canvas, v, color) {            // small traffic curve in the top bar
    const W = 96, H = 26, dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
    const g = canvas.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    if (v.length < 2) return;
    const hi = Math.max(1, ...v), x = i => W * i / (v.length - 1), y = a => H - 2 - (H - 4) * a / hi;
    g.beginPath(); v.forEach((a, i) => i ? g.lineTo(x(i), y(a)) : g.moveTo(x(i), y(a)));
    g.strokeStyle = color; g.lineWidth = 1.2; g.stroke();
    g.lineTo(W, H); g.lineTo(0, H); g.closePath(); g.fillStyle = 'rgba(63,182,168,.12)'; g.fill();
  }

  return {line, spark};
})();
