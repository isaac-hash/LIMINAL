// The landing page's animation and interaction code (pipeline, orbit, pricing, benchmark chart), moved from the
// Design file unchanged. DCLogic is a 10-line stand-in: setState stores state and asks React to re-render.
class DCLogic {
  constructor(props, rerender) { this.props = props || {}; this.state = {}; this._rerender = rerender; }
  setState(patch) { Object.assign(this.state, patch || {}); if (this._rerender) this._rerender(); }
}
/** Phones and tablets: sections follow each other in normal flow. Stacked, they all stay on screen behind each other,
 *  and move whenever the browser's address bar slides in or out. Same query as in landing.css. */
const FLAT = '(max-width:900px), (pointer:coarse)';

export default class LandingLogic extends DCLogic {
  /** Can the visitor see it? Off screen, or behind the sections stacked over it (startScroll), it need not be drawn. */
  seen(el, margin = 0) {
    const r = el.getBoundingClientRect(), sec = el.closest('section');
    return r.bottom > -margin && r.top < window.innerHeight + margin && !(sec && this.covered && this.covered.has(sec));
  }
  componentDidMount() {
    this.startBench();
    this.startPipe();
    this.startOrbit();
    this.startPrice();
    this.startScroll();
    this.alive = true;
    const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // A 3D graph (nodes and the links between them) made of light, slowly turning; part of it streams away to the right.
    const N = [[-0.55,-0.25,0.2],[-0.1,-0.6,-0.3],[0.45,-0.45,0.25],[-0.35,0.2,-0.45],[0.15,0.05,0.5],[0.6,0.2,-0.2],[-0.6,0.62,0.15],[0.1,0.6,-0.1],[0.5,0.72,0.35]];
    const E = [[0,1],[1,2],[0,3],[0,4],[1,4],[2,5],[4,5],[3,6],[3,7],[4,7],[5,8],[7,8],[6,7],[2,4]];
    const P = [], n = 9000;
    const g = () => { let u = 0; for (let k = 0; k < 4; k++) u += Math.random(); return (u - 2) / 2; };
    for (let i = 0; i < n; i++) {
      const r = Math.random(); let x, y, z;
      if (r < 0.5) { const c = N[i % N.length], s = (i % N.length === 4) ? 0.16 : 0.11; x = c[0] + g() * s; y = c[1] + g() * s; z = c[2] + g() * s; }
      else if (r < 0.93) { const e = E[i % E.length], a = N[e[0]], b = N[e[1]], t = Math.random(), j = 0.018; x = a[0] + (b[0] - a[0]) * t + g() * j; y = a[1] + (b[1] - a[1]) * t + g() * j; z = a[2] + (b[2] - a[2]) * t + g() * j; }
      else { x = (Math.random() - 0.5) * 3; y = (Math.random() - 0.5) * 2.2; z = (Math.random() - 0.5) * 2; }
      const stream = Math.random() < 0.34, prism = !stream && Math.random() < 0.05 && x < 0 && y > -0.1;
      P.push({ x, y, z, ph: Math.random(), sp: 0.04 + Math.random() * 0.09, stream, prism, hue: (y + 0.2) * 260 + Math.random() * 30, sz: Math.random() < 0.06 ? 2.2 : 1.1 });
    }
    // The mouse turns it while it is over the graph; otherwise it keeps turning by itself, from wherever it was left.
    const turn = { yaw: 0.5, tilt: 0, toYaw: 0.5, toTilt: 0, spin: 1, on: false, x: 0, y: 0, last: 0 };
    const move = (e) => {
      const cv = document.getElementById('lim-field');
      if (!cv || e.pointerType === 'touch') return;
      const r = cv.getBoundingClientRect(), W = r.width, H = r.height, S = Math.min(W * 0.36, H * 0.46);
      const near = Math.hypot(e.clientX - r.left - W * (W < 900 ? 0.5 : 0.56), e.clientY - r.top - H * 0.4) < S * 1.15;
      const on = near && !!(e.target.closest && e.target.closest('.field'));
      if (on && !turn.on) { turn.toYaw = turn.yaw; turn.toTilt = turn.tilt; }
      else if (on) { turn.toYaw -= (e.clientX - turn.x) * 0.006; turn.toTilt = Math.max(-1.1, Math.min(1.1, turn.toTilt + (e.clientY - turn.y) * 0.005)); }
      turn.on = on; turn.x = e.clientX; turn.y = e.clientY;
    };
    const away = () => { turn.on = false; };
    if (!still) {
      window.addEventListener('pointermove', move); document.documentElement.addEventListener('pointerleave', away);
      this.dropMouse = () => { window.removeEventListener('pointermove', move); document.documentElement.removeEventListener('pointerleave', away); };
    }
    // One label at a time: typed out beside a node, held, backspaced, then the next node with the next value.
    const TIPS = ['survey', '39,654,385', 'blog post', '73,000,000', 'invoice', '£4,200', 'news article', 'copied', 'delivery record', 'trust 0.99'];
    const TYPE = 75, HOLD = 1500, ERASE = 38, GAP = 450, tip = { n: -1, node: -1, t: 0 };
    const label = (c, now, W, H, at) => {
      const seen = Math.max(0, 1 - window.scrollY / (H * 0.35)), wide = W >= 900, edge = wide ? 190 : 12;
      if (!seen) return;
      const full = () => '[node: ' + TIPS[tip.n] + ']', len = tip.n < 0 ? 0 : full().length;
      if (tip.n < 0 || now - tip.t > len * (TYPE + ERASE) + HOLD + GAP) {
        const free = N.map((_, i) => i).filter((i) => { const q = at(N[i]); return i !== tip.node && q[0] > edge && q[0] < W - edge && q[1] > 40 && q[1] < H * 0.6; });
        if (!free.length) return;
        tip.node = free[Math.floor(Math.random() * free.length)]; tip.n = (tip.n + 1) % TIPS.length; tip.t = now; tip.left = null;
      }
      const text = full(), el = now - tip.t, typed = text.length * TYPE;
      const k = el < typed ? Math.ceil(el / TYPE) : el < typed + HOLD ? text.length : Math.max(0, text.length - Math.ceil((el - typed - HOLD) / ERASE));
      if (!k) return;
      const [x, y] = at(N[tip.node]), size = wide ? 13 : 12;
      c.save(); c.globalCompositeOperation = 'source-over'; c.globalAlpha = seen;
      c.font = '500 ' + size + "px 'JetBrains Mono', monospace"; c.textBaseline = 'middle';
      const cw = c.measureText('0').width, h = size + 17, room = text.length * cw + 30;
      if (tip.left === null) tip.left = x + 34 + room > W - (wide ? edge : 8);
      const left = tip.left, w = left ? room : k * cw + 30, bx = Math.max(8, Math.min(W - room - 8, left ? x - 34 - room : x + 34)), by = Math.max(8, y - 34 - h / 2);
      c.strokeStyle = c.fillStyle = '#FFFFFF'; c.lineWidth = 1.25;
      c.beginPath(); c.arc(x, y, 9, 0, Math.PI * 2); c.stroke();
      const jx = left ? bx + w : bx, a = Math.atan2(by + h / 2 - y, jx - x);
      c.beginPath(); c.moveTo(x + Math.cos(a) * 9, y + Math.sin(a) * 9); c.lineTo(jx, by + h / 2); c.stroke();
      c.beginPath(); c.roundRect(bx, by, w, h, 8); c.stroke();
      for (let i = 0; i < k; i++) c.fillText(text[i], bx + 11 + i * cw, by + h / 2 + 1);
      const busy = el < typed || el > typed + HOLD;
      if (busy || Math.floor(el / 400) % 2) c.fillRect(bx + 12 + k * cw, by + (h - size) / 2 - 1, 2, size + 2);
      c.restore();
    };
    const t0 = performance.now();
    const frame = (now) => {
      if (!this.alive) return;
      const dt = Math.min(0.1, Math.max(0, (now - (turn.last || now)) / 1000)), ease = (rate) => 1 - Math.exp(-rate * dt); turn.last = now;
      turn.spin += ((turn.on ? 0 : 1) - turn.spin) * ease(2.5);
      if (!turn.on) { turn.toYaw += 0.11 * turn.spin * dt; turn.toTilt -= turn.toTilt * ease(0.8); }
      turn.yaw += (turn.toYaw - turn.yaw) * ease(9); turn.tilt += (turn.toTilt - turn.tilt) * ease(9);
      const cv = document.getElementById('lim-field');
      if (cv && this.seen(cv)) {
        const dpr = Math.min(2, window.devicePixelRatio || 1), W = cv.clientWidth, H = cv.clientHeight;
        if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
        const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
        c.globalCompositeOperation = 'lighter';
        const t = still ? 6 : (now - t0) / 1000, ay = still ? 1.16 : turn.yaw, ax = -0.28 + Math.sin(t * 0.21) * 0.08 + turn.tilt;
        const cy = Math.cos(ay), sy = Math.sin(ay), cx = Math.cos(ax), sx = Math.sin(ax);
        const S = Math.min(W * 0.36, H * 0.46), ox = W * (W < 900 ? 0.5 : 0.56), oy = H * 0.4;
        for (const p of P) {
          let x = p.x * cy + p.z * sy, z = -p.x * sy + p.z * cy, y = p.y * cx - z * sx; z = p.y * sx + z * cx;
          let a = 1, dx = 0, dy = 0;
          if (p.stream) { const f = (t * p.sp + p.ph) % 1, e = f * f; dx = e * 1.6; dy = -e * 0.35 + Math.sin(f * 9 + p.ph * 6) * 0.03 * f; a = 1 - f; }
          const k = 2.6 / (2.6 + z), X = ox + (x + dx) * S * k, Y = oy + (y + dy) * S * k;
          const d = Math.max(0.15, Math.min(1, 0.75 - z * 0.45)) * a;
          if (p.prism) { c.fillStyle = 'hsla(' + (p.hue % 360) + ',95%,62%,' + (0.5 * d).toFixed(3) + ')'; c.fillRect(X - 10, Y, 22 * k, 1); }
          else { c.fillStyle = 'rgba(255,255,255,' + (0.85 * d).toFixed(3) + ')'; const z2 = p.sz * k; c.fillRect(X, Y, z2, z2); }
        }
        if (!still) label(c, now, W, H, (n) => {
          const x = n[0] * cy + n[2] * sy, z0 = -n[0] * sy + n[2] * cy, y = n[1] * cx - z0 * sx, k = 2.6 / (2.6 + n[1] * sx + z0 * cx);
          return [ox + x * S * k, oy + y * S * k];
        });
      }
      if (!still) requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    this.posters(still);
  }
  posters(still) {
    // Line-art posters, always moving: each shape is built from columns of short dashes.
    // Rows slide sideways in travelling waves, a glitch band sweeps through, and the shapes themselves turn and breathe.
    const spec = ['#7CF6FF', '#9B7CFF', '#FF7AD9', '#FFC46B'];
    const rgb = spec.map((c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16)));
    const specAt = (u) => { const x = Math.max(0, Math.min(0.999, u)) * 3, i = Math.floor(x), f = x - i, a = rgb[i], b = rgb[i + 1];
      return 'rgb(' + a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(',') + ')'; };
    const sq = (x) => Math.sqrt(Math.max(0, x));
    let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const noise = Array.from({ length: 256 }, () => rnd());
    // each builder returns columns: {x (0..1), segs: [[y0,y1],...], edge (0..1 how much rainbow), a (alpha)}
    const build = {
      split: (t) => {
        const cols = [], n = 46, r = 0.36 + 0.015 * Math.sin(t * 0.7), off = 0.08 * Math.sin(t * 0.5);
        const sep = 0.05 * (0.5 + 0.5 * Math.sin(t * 0.3));
        for (let i = 0; i < n; i++) {
          const u = (i + 0.5) / n, d = u - 0.5; if (Math.abs(d) >= r) continue;
          const h = sq(r * r - d * d), left = d < 0, cy = 0.5 + (left ? off : -off);
          cols.push({ x: u + (left ? -sep : sep), segs: [[cy - h, cy + h]], edge: Math.abs(d) > r - 0.07 || Math.abs(d) < 0.03 ? 1 : 0, a: 1 });
        }
        return cols;
      },
      ring: (t) => {
        // a turning sphere of meridians, with a band cut out of it that tilts as it turns
        const cols = [], n = 46, R = 0.39, rot = t * 0.35;
        for (let i = 0; i < n; i++) {
          const ph = (i / n) * Math.PI * 2 + rot, c = Math.cos(ph); if (c <= 0.02) continue;
          const x = 0.5 + R * Math.sin(ph), d = x - 0.5, h = sq(R * R - d * d);
          const band = 0.07 + 0.02 * Math.sin(t * 0.6), tilt = 0.1 * Math.sin(t * 0.4);
          const m = 0.5 + tilt * (d / R);
          const segs = [[0.5 - h, m - band], [m + band, 0.5 + h]].filter((g) => g[1] - g[0] > 0.01);
          cols.push({ x, segs, edge: c < 0.45 ? 1 : 0, a: 0.35 + 0.65 * c });
        }
        return cols;
      },
      fall: (t) => {
        const cols = [], n = 46, st = 0.5 + 0.5 * Math.sin(t * 0.3);
        for (let i = 0; i < n; i++) {
          const u = (i + 0.5) / n, q = Math.floor(u * 6) / 5.4;
          const base = 0.12 + 0.68 * (u * (1 - st * 0.6) + q * st * 0.6);
          const top = Math.min(0.86, base + 0.07 * Math.sin(u * 6 - t * 1.2) * (0.4 + u));
          cols.push({ x: u, segs: [[top, 0.9]], edge: u < 0.09 || u > 0.9 ? 1 : 0, a: 1 });
        }
        return cols;
      },
    };
    const marks = Array.from(document.querySelectorAll('.poster .mark'));
    const glyphs = '▮▯|║▌▐◆';
    const word = '◆ LIMINAL';
    const posters = Array.from(document.querySelectorAll('.poster'));
    const io = 'IntersectionObserver' in window ? new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) e.target.classList.add('in'); }), { threshold: 0.15 }) : null;
    posters.forEach((p) => io ? io.observe(p) : p.classList.add('in'));
    const t0 = performance.now();
    const draw = (now) => {
      if (!this.alive) return;
      const t = still ? 0 : (now - t0) / 1000;
      document.querySelectorAll('canvas.art-cv').forEach((cv, ci) => {
        const r = cv.getBoundingClientRect();
        if (!still && !this.seen(cv, 80)) return;
        const dpr = Math.min(2, window.devicePixelRatio || 1), W = cv.clientWidth, H = cv.clientHeight || W;
        if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
        const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
        const tt = t + ci * 2.3;
        const cols = (build[cv.dataset.art] || build.split)(tt);
        const lw = Math.max(1.8, W / 140), dh = Math.max(9, H / 18), gapY = Math.max(1.2, dh * 0.1);
        for (const col of cols) {
          const x0 = col.x * W, colour = col.edge ? specAt(col.x) : '#ECECEF';
          c.globalAlpha = (col.edge ? 0.95 : 0.86) * col.a; c.fillStyle = colour;
          for (const [y0, y1] of col.segs) {
            for (let y = y0 * H; y < y1 * H; y += dh) {
              const yn = (y + dh / 2) / H;
              // slices slide sideways in one slow, smooth wave
              const dx = Math.sin(yn * 5.5 - tt * 1.1) * W * 0.018 + Math.sin(yn * 2.2 + tt * 0.6) * W * 0.008;
              c.fillRect(x0 + dx - lw / 2, y, lw, Math.min(dh - gapY, y1 * H - y));
            }
          }
        }
        c.globalAlpha = 1;
        const m = marks[ci];   // the mark keeps breaking into bars and putting itself back together
        if (m) { const ph = (tt * 0.12) % 1; const k = ph < 0.8 ? 0 : 0.6 * Math.sin(Math.PI * (ph - 0.8) / 0.2);
          m.textContent = k < 0.05 ? word : word.split('').map((ch, j) => ch === ' ' ? ' ' : noise[(j * 31 + Math.floor(tt * 5)) % 256] < k ? glyphs[(j + Math.floor(tt * 6)) % glyphs.length] : ch).join(''); }
      });
      if (!still) requestAnimationFrame(draw);
    };
    requestAnimationFrame(draw);
  }
  componentWillUnmount() {
    if (this.dropMouse) this.dropMouse(); this.alive = false; clearInterval(this.benchTimer); }
  startPipe() {
    const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // Illustrative runs: three sources go in, LIMINAL weighs them, one answer comes out with a label.
    const EX = [
      { tab: 'Market size', q: 'How many micro-enterprises are there in Lagos?',
        src: [['National survey', 'official', '3,224,324'], ['Blog post', 'blog', '11,000,000'], ['News article', 'press', '3.2 million']],
        edges: [[0, 1, 'x'], [2, 0, 'c'], [2, 1, 'x']], w: [0.82, 0.12, 0.06], win: 0, ans: 3224324, fmt: (v) => Math.round(v).toLocaleString('en-GB'), conf: 0.92, label: 'trust',
        why: 'The article copied the survey, so it adds no new evidence. The blog stands alone.' },
      { tab: 'Invoice check', q: 'How much do we owe on order PO-1182?',
        src: [['Purchase order', 'system', '£4,200'], ['Delivery record', 'warehouse', '£4,200'], ['Supplier invoice', 'supplier', '£4,620']],
        edges: [[0, 1, 'a'], [0, 2, 'x'], [1, 2, 'x']], w: [0.48, 0.44, 0.08], win: 0, ans: 4200, fmt: (v) => '£' + Math.round(v).toLocaleString('en-GB'), conf: 0.71, label: 'check',
        why: 'Order and delivery agree; the invoice is £420 over. It goes to a person, with the reason.' },
      { tab: 'Pharmacies', q: 'How many pharmacies are registered in Abuja?',
        src: [['Regulator register', 'official', '1,084'], ['Business directory', 'directory', '1,150'], ['Old blog post', 'blog', '2,300']],
        edges: [[0, 1, 'a'], [0, 2, 'x'], [1, 2, 'x']], w: [0.70, 0.24, 0.06], win: 0, ans: 1084, fmt: (v) => Math.round(v).toLocaleString('en-GB'), conf: 0.88, label: 'trust',
        why: 'The register and the directory land close together; the old blog is far off on its own.' },
    ];
    const NS = 'http://www.w3.org/2000/svg';
    const srcY = [92, 196, 300], gp = [[520, 175], [640, 205], [575, 320]];
    const wire = (y) => 'M300 ' + (y + 36) + ' C370 ' + (y + 36) + ' 360 240 430 240';
    const build = (root) => {
      root.innerHTML = '<div class="pl-tabs" role="tablist">' + EX.map((e, i) => '<button type="button" role="tab" class="pl-tab" data-i="' + i + '"><span>0' + (i + 1) + '</span>' + e.tab + '<i></i></button>').join('') + '</div>' +
        '<div class="pl-q"><p style="margin:0"><span class="mono" style="margin-right:10px">Question</span><b id="pl-q"></b></p><p class="mono" style="margin:0">Illustrative run</p></div>' +
        '<div class="pl-stage"><svg viewBox="0 0 1000 470" id="pl-svg" aria-hidden="true"><defs>' +
        '<linearGradient id="plSpec" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#8B6CFF"/><stop offset="0.4" stop-color="#9B7CFF"/><stop offset="0.75" stop-color="#B9A6FF"/><stop offset="1" stop-color="#D9D0FF"/></linearGradient>' +
        '<filter id="plGlow" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="9"/></filter></defs>' +
        '<text x="20" y="54" fill="#8E8E93" font-family="JetBrains Mono, monospace" font-size="12" letter-spacing="2.5">01 · YOUR LLM READS</text>' +
        '<text x="430" y="54" fill="#8E8E93" font-family="JetBrains Mono, monospace" font-size="12" letter-spacing="2.5">02 · LIMINAL WEIGHS</text>' +
        '<text x="770" y="54" fill="#8E8E93" font-family="JetBrains Mono, monospace" font-size="12" letter-spacing="2.5">03 · ANSWER</text>' +
        srcY.map((y, i) => '<path id="pl-w' + i + '" d="' + wire(y) + '" fill="none" stroke="#26262E" stroke-width="2"/>').join('') +
        '<path id="pl-w3" d="M700 240 C735 240 735 240 770 240" fill="none" stroke="#26262E" stroke-width="2"/>' +
        srcY.map((y, i) => '<g id="pl-s' + i + '"><rect x="20" y="' + y + '" width="280" height="72" rx="12" fill="#121217" stroke="#2A2A32"/>' +
          '<circle cx="300" cy="' + (y + 36) + '" r="6" fill="#050506" stroke="#B4B4B8" stroke-width="2"/>' +
          '<text x="40" y="' + (y + 30) + '" fill="#F4F4F5" font-family="Inter, sans-serif" font-size="15" font-weight="600" id="pl-sn' + i + '"></text>' +
          '<text x="40" y="' + (y + 52) + '" fill="#6E6E75" font-family="JetBrains Mono, monospace" font-size="11" letter-spacing="1.5" id="pl-st' + i + '"></text>' +
          '<text x="282" y="' + (y + 44) + '" text-anchor="end" fill="#F4F4F5" font-family="Inter, sans-serif" font-size="20" font-weight="300" id="pl-sv' + i + '"></text></g>').join('') +
        '<rect x="430" y="80" width="270" height="320" rx="16" fill="#0E0E12" stroke="#2A2A32"/>' +
        '<circle cx="430" cy="240" r="6" fill="#050506" stroke="#B4B4B8" stroke-width="2"/><circle cx="700" cy="240" r="6" fill="#050506" stroke="#B4B4B8" stroke-width="2"/>' +
        '<g id="pl-scan" opacity="0"><circle cx="578" cy="240" r="118" fill="none" stroke="url(#plSpec)" stroke-width="1.5" stroke-dasharray="3 11"/><circle cx="578" cy="240" r="96" fill="none" stroke="#2A2A32" stroke-width="1" stroke-dasharray="1 7"/></g>' +
        '<g id="pl-edges"></g><g id="pl-parts"></g>' +
        gp.map((p, i) => '<g id="pl-n' + i + '"><circle cx="' + p[0] + '" cy="' + p[1] + '" r="15" fill="none" stroke="#F4F4F5" stroke-width="1.5" opacity="0" id="pl-nr' + i + '"/>' +
          '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="20" fill="none" stroke="url(#plSpec)" stroke-width="2" opacity="0.7" id="pl-nw' + i + '"/>' +
          '<text x="' + (i === 2 ? p[0] + 44 : p[0] - 44) + '" y="' + (p[1] + 4) + '" text-anchor="' + (i === 2 ? 'start' : 'end') + '" fill="#8E8E93" font-family="JetBrains Mono, monospace" font-size="10" id="pl-nwt' + i + '"></text>' +
          '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="26" fill="url(#plSpec)" opacity="0" filter="url(#plGlow)" id="pl-ng' + i + '"/>' +
          '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="15" fill="#121217" stroke="#B4B4B8" stroke-width="2" id="pl-nc' + i + '"/>' +
          '<text x="' + p[0] + '" y="' + (i === 2 ? p[1] + 48 : p[1] - 46) + '" text-anchor="middle" fill="#B4B4B8" font-family="JetBrains Mono, monospace" font-size="11" id="pl-nl' + i + '"></text></g>').join('') +
        '<text x="450" y="392" fill="#6E6E75" font-family="JetBrains Mono, monospace" font-size="10.5" letter-spacing="1"><tspan fill="#ECECEF">━ agrees</tspan>   <tspan fill="#FF7AD9">┅ contradicts</tspan>   <tspan fill="#7CF6FF">┈ copied</tspan></text>' +
        '<rect x="770" y="80" width="210" height="320" rx="16" fill="#121217" stroke="#2A2A32"/><circle cx="770" cy="240" r="6" fill="#050506" stroke="#B4B4B8" stroke-width="2"/>' +
        '<text x="792" y="200" fill="#F4F4F5" font-family="Inter, sans-serif" font-size="40" font-weight="200" letter-spacing="-1.5" id="pl-ans"></text>' +
        '<text x="792" y="248" fill="#8E8E93" font-family="JetBrains Mono, monospace" font-size="12">confidence</text><text x="958" y="248" text-anchor="end" fill="#F4F4F5" font-family="JetBrains Mono, monospace" font-size="12" id="pl-conf"></text>' +
        '<rect x="792" y="260" width="166" height="4" fill="#1E1E24"/><rect x="792" y="260" width="0" height="4" fill="url(#plSpec)" id="pl-bar"/>' +
        '<text x="792" y="306" fill="#8E8E93" font-family="JetBrains Mono, monospace" font-size="12">label</text>' +
        '<g id="pl-chip" opacity="0"><rect x="888" y="291" width="70" height="22" rx="11" id="pl-chipr"/><text x="923" y="306" text-anchor="middle" fill="#050506" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" letter-spacing="1.5" id="pl-chipt"></text></g>' +
        '<circle r="5" fill="#F4F4F5" id="pl-p0" opacity="0"/><circle r="5" fill="#F4F4F5" id="pl-p1" opacity="0"/><circle r="5" fill="#F4F4F5" id="pl-p2" opacity="0"/><circle r="6" fill="url(#plSpec)" id="pl-p3" opacity="0"/>' +
        '<text x="20" y="440" fill="#B4B4B8" font-family="Inter, sans-serif" font-size="14" id="pl-why" opacity="0"></text>' +
        '</svg></div><div class="pl-foot"><span class="mono">13–60 ms per decision · CPU</span><span class="mono">liminal/decide</span></div>';
      root.querySelectorAll('.pl-tab').forEach((b) => b.addEventListener('click', () => { this.pipeAuto = false; this.pipeGo(+b.dataset.i); }));
    };
    const $ = (id) => document.getElementById(id);
    const clamp = (x) => Math.max(0, Math.min(1, x)), ramp = (t, a, b) => clamp((t - a) / (b - a)), ease = (p) => 1 - Math.pow(1 - p, 3);
    const CYC = 9.8;
    this.pipeAuto = true;
    this.pipeGo = (i) => {
      this.pipeI = i; this.pipeT0 = performance.now(); const e = EX[i];
      $('pl-q').textContent = e.q; $('pl-why').textContent = e.why;
      e.src.forEach((sv, k) => { $('pl-sn' + k).textContent = sv[0]; $('pl-st' + k).textContent = sv[1].toUpperCase(); $('pl-sv' + k).textContent = sv[2]; $('pl-nl' + k).textContent = sv[2]; });
      const ed = $('pl-edges'); ed.innerHTML = '';
      e.edges.forEach(([u, v, ty], k) => {
        const p = document.createElementNS(NS, 'path'); const [x1, y1] = gp[u], [x2, y2] = gp[v];
        p.setAttribute('d', 'M' + x1 + ' ' + y1 + ' L' + x2 + ' ' + y2); p.setAttribute('fill', 'none');
        p.setAttribute('stroke', ty === 'a' ? '#ECECEF' : ty === 'x' ? '#FF7AD9' : '#7CF6FF'); p.setAttribute('stroke-width', '2');
        if (ty !== 'a') p.setAttribute('stroke-dasharray', ty === 'x' ? '7 6' : '2 5');
        p.setAttribute('opacity', '0'); p.id = 'pl-e' + k; ed.appendChild(p);
      });
      const pa = $('pl-parts'); pa.innerHTML = '';
      e.edges.forEach(([u, v, ty], k) => { for (let j = 0; j < 2; j++) { const c = document.createElementNS(NS, 'circle'); c.id = 'pl-ep' + k + '_' + j; c.setAttribute('r', '2.5'); c.setAttribute('opacity', '0'); c.setAttribute('fill', ty === 'a' ? '#F4F4F5' : ty === 'x' ? '#FF7AD9' : '#7CF6FF'); pa.appendChild(c); } });
      document.querySelectorAll('.pl-tab').forEach((b, k) => { b.classList.toggle('on', k === i); b.setAttribute('aria-selected', k === i ? 'true' : 'false'); });
      $('pl-chipr').setAttribute('fill', e.label === 'trust' ? '#D8FF5C' : '#FFB25C'); $('pl-chipt').textContent = e.label.toUpperCase();
    };
    const at = (p, f) => { const L = p.getTotalLength(), q = p.getPointAtLength(L * f); return q; };
    const frame = (now) => {
      if (!this.alive) return;
      const root = document.getElementById('lim-pipe');
      if (root) {
        if (!root.querySelector('#pl-svg')) { build(root); this.pipeGo(this.pipeI || 0); }
        if (still || this.seen(root)) {
          let t = still ? CYC : (now - this.pipeT0) / 1000;
          if (t > CYC && this.pipeAuto && !still) { this.pipeGo((this.pipeI + 1) % EX.length); t = 0; }
          t = Math.min(t, CYC);
          const e = EX[this.pipeI];
          const tab = document.querySelectorAll('.pl-tab i')[this.pipeI]; document.querySelectorAll('.pl-tab i').forEach((x) => x.style.transform = 'scaleX(0)');
          if (tab) tab.style.transform = 'scaleX(' + (this.pipeAuto ? clamp(t / CYC) : 1) + ')';
          for (let k = 0; k < 3; k++) {
            const a = ease(ramp(t, 0.1 + k * 0.25, 0.7 + k * 0.25)), g = $('pl-s' + k);
            g.setAttribute('opacity', a.toFixed(3)); g.setAttribute('transform', 'translate(' + ((1 - a) * -20).toFixed(1) + ' 0)');
            const pf = ramp(t, 1.3 + k * 0.2, 2.3 + k * 0.2), pk = $('pl-p' + k);
            if (pf > 0 && pf < 1) { const q = at($('pl-w' + k), ease(pf)); pk.setAttribute('cx', q.x); pk.setAttribute('cy', q.y); pk.setAttribute('opacity', '1'); } else pk.setAttribute('opacity', '0');
            const na = ease(ramp(t, 2.1 + k * 0.2, 2.6 + k * 0.2));
            $('pl-n' + k).setAttribute('opacity', na.toFixed(3));
          }
          const dec = ease(ramp(t, 4.5, 5.0));
          e.edges.forEach(([u, v, ty], k) => {
            const el = $('pl-e' + k); if (!el) return;
            const d = ease(ramp(t, 2.9 + k * 0.3, 3.5 + k * 0.3)), [x1, y1] = gp[u], [x2, y2] = gp[v];
            el.setAttribute('d', 'M' + x1 + ' ' + y1 + ' L' + (x1 + (x2 - x1) * d).toFixed(1) + ' ' + (y1 + (y2 - y1) * d).toFixed(1));
            el.setAttribute('opacity', d > 0 ? (0.9 - 0.35 * dec * (u === e.win || v === e.win ? 0 : 1)).toFixed(3) : '0');
            // messages travel along the links while LIMINAL weighs: agreement both ways, copies one way, contradictions collide mid-way
            const on = ramp(t, 3.5 + k * 0.3, 3.8 + k * 0.3);
            for (let j = 0; j < 2; j++) {
              const pt = $('pl-ep' + k + '_' + j); if (!pt) continue;
              let f = (t * 0.55 + k * 0.31 + j * 0.5) % 1, a = on;
              let fx = f;
              if (ty === 'a' && j === 1) fx = 1 - f;
              if (ty === 'x') { fx = j === 0 ? f * 0.5 : 1 - f * 0.5; a *= f < 0.85 ? 1 : (1 - f) / 0.15; }
              if (ty === 'c' && j === 1) { a = 0; }
              a *= 1 - 0.5 * dec;
              pt.setAttribute('cx', (x1 + (x2 - x1) * fx).toFixed(1)); pt.setAttribute('cy', (y1 + (y2 - y1) * fx).toFixed(1));
              pt.setAttribute('opacity', a.toFixed(3));
              pt.setAttribute('r', ty === 'x' && f > 0.85 ? (2.5 + 6 * (f - 0.85) / 0.15).toFixed(1) : '2.5');
            }
          });
          // weighing: each claim's weight ring wobbles, then settles on its final weight
          const conv = ramp(t, 3.4, 4.7);
          const sc = $('pl-scan'); sc.setAttribute('opacity', (0.9 * ramp(t, 2.6, 3.1) * (1 - ramp(t, 4.6, 5.2))).toFixed(3)); sc.setAttribute('transform', 'rotate(' + ((t * 40) % 360).toFixed(1) + ' 578 240)');
          for (let k = 0; k < 3; k++) {
            const wv = Math.max(0.02, e.w[k] + (1 - conv) * 0.22 * Math.sin(t * 7 + k * 2.1)), vis = ramp(t, 3.2, 3.6);
            $('pl-nw' + k).setAttribute('r', (18 + 22 * wv).toFixed(1)); $('pl-nw' + k).setAttribute('opacity', (0.75 * vis * (k === e.win ? 1 : 1 - 0.6 * dec)).toFixed(3));
            $('pl-nwt' + k).textContent = 'w ' + wv.toFixed(2); $('pl-nwt' + k).setAttribute('opacity', vis.toFixed(3));
            const rp = $('pl-nr' + k);
            if (k === e.win && t > 5.0) { const f = ((t - 5.0) / 1.3) % 1; rp.setAttribute('r', (15 + 44 * f).toFixed(1)); rp.setAttribute('opacity', (0.6 * (1 - f)).toFixed(3)); } else rp.setAttribute('opacity', '0');
          }
          for (let k = 0; k < 3; k++) {
            const w = k === e.win;
            $('pl-ng' + k).setAttribute('opacity', (w ? 0.7 * dec : 0).toFixed(3));
            $('pl-nc' + k).setAttribute('fill', w && dec > 0.5 ? '#F4F4F5' : '#121217');
            $('pl-nc' + k).setAttribute('opacity', (w ? 1 : 1 - 0.55 * dec).toFixed(3));
            $('pl-nl' + k).setAttribute('fill', w && dec > 0.5 ? '#F4F4F5' : '#8E8E93');
          }
          const pf = ramp(t, 5.0, 5.6), p3 = $('pl-p3');
          if (pf > 0 && pf < 1) { const q = at($('pl-w3'), ease(pf)); p3.setAttribute('cx', q.x); p3.setAttribute('cy', q.y); p3.setAttribute('opacity', '1'); } else p3.setAttribute('opacity', '0');
          const ar = ease(ramp(t, 5.5, 6.6));
          $('pl-ans').textContent = ar > 0 ? e.fmt(e.ans * ar) : '—';
          $('pl-conf').textContent = (e.conf * ar).toFixed(2);
          $('pl-bar').setAttribute('width', (166 * e.conf * ar).toFixed(1));
          $('pl-chip').setAttribute('opacity', ease(ramp(t, 6.5, 6.9)).toFixed(3));
          $('pl-why').setAttribute('opacity', ease(ramp(t, 6.8, 7.4)).toFixed(3));
        }
      }
      if (!still || !this.pipeDrawn) { this.pipeDrawn = true; requestAnimationFrame(frame); }
    };
    this.pipeI = 0; this.pipeT0 = performance.now();
    requestAnimationFrame(frame);
  }
  startOrbit() {
    const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // A ring of cards turning around a sphere of points; the ring never stops, it only slows under the pointer.
    const pts = [], N = 1500, ga = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < N; i++) { const y = 1 - (i / (N - 1)) * 2, r = Math.sqrt(1 - y * y), th = ga * i; pts.push([Math.cos(th) * r, y, Math.sin(th) * r]); }
    let ang = 0, speed = 1, last = performance.now(), hover = false;
    const stage = document.getElementById('lim-orbit');
    if (stage) { stage.addEventListener('pointerenter', () => hover = true); stage.addEventListener('pointerleave', () => hover = false); }
    const frame = (now) => {
      if (!this.alive) return;
      const dt = Math.min(0.05, (now - last) / 1000); last = now;
      const st = document.getElementById('lim-orbit');
      if (st) {
        const vis = this.seen(st), flat = window.matchMedia(FLAT).matches;
        speed += ((hover ? 0.25 : 1) - speed) * Math.min(1, dt * 3);
        if (!still) ang += dt * 9 * speed;
        if (vis || still) {
          const cards = st.querySelectorAll('.oc'), n = cards.length, R = st.clientWidth < 900 ? 280 : 560;
          cards.forEach((c, i) => {
            const a = ang + (360 / n) * i, rad = a * Math.PI / 180, z = Math.cos(rad);
            c.style.transform = 'rotateY(' + a.toFixed(2) + 'deg) translateZ(' + R + 'px)';
            c.style.opacity = (0.25 + 0.75 * Math.max(0, (z + 0.35) / 1.35)).toFixed(3);
            if (!flat) c.style.filter = 'brightness(' + (0.45 + 0.55 * Math.max(0, z)).toFixed(2) + ')';
          });
          const cv = document.getElementById('lim-orb');
          if (cv) {
            const dpr = Math.min(2, window.devicePixelRatio || 1), W = cv.clientWidth, H = cv.clientHeight;
            if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
            const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
            const cx = W / 2, cy = H / 2, S = W * 0.36, ry = (still ? 0.6 : now / 1000 * 0.25), tilt = 0.35;
            const halo = g.createRadialGradient(cx, cy, S * 0.6, cx, cy, S * 1.35);
            halo.addColorStop(0, 'rgba(155,124,255,0.16)'); halo.addColorStop(0.6, 'rgba(124,246,255,0.05)'); halo.addColorStop(1, 'rgba(0,0,0,0)');
            g.fillStyle = halo; g.fillRect(0, 0, W, H);
            g.globalCompositeOperation = 'lighter';
            const cr = Math.cos(ry), sr = Math.sin(ry), ct = Math.cos(tilt), stt = Math.sin(tilt);
            for (const [x0, y0, z0] of pts) {
              let x = x0 * cr + z0 * sr, z = -x0 * sr + z0 * cr, y = y0 * ct - z * stt; z = y0 * stt + z * ct;
              if (z < -0.15) continue;
              const px = cx + x * S, py = cy + y * S, rim = 1 - Math.abs(z), b = 0.25 + 0.75 * Math.max(0, z);
              const hue = 190 + (x + 1) * 70;
              g.fillStyle = rim > 0.8 ? 'hsla(' + hue.toFixed(0) + ',90%,70%,' + (0.55 * rim).toFixed(3) + ')' : 'rgba(255,255,255,' + (0.75 * b).toFixed(3) + ')';
              const sz = 1 + 1.2 * Math.max(0, z);
              g.fillRect(px, py, sz, sz);
            }
            g.globalCompositeOperation = 'source-over';
          }
        }
      }
      if (!still) requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }
  startPrice() {
    // Pricing calculator: pick a plan, drag the monthly volume, see the bill and how far $10 of credit goes.
    const PL = [
      { k: 'liminal/decide', name: 'Decide', rate: 0.10, unit: 'calls', what: 'Send claims from your own extraction; get decisions, confidence and the audit trail.' },
      { k: 'liminal/documents', name: 'Documents', rate: 0.10, unit: 'documents read', what: 'Send a question and up to 24 documents; we read them and decide.' },
      { k: 'Bring your own key', name: 'Your own key', rate: 0.03, unit: 'documents read', what: 'Documents are read on your own model provider\'s key; you pay us only for LIMINAL.' },
    ];
    const DOCS = 5, VERIFY = 0.50 / DOCS;   // Verify is $0.50 per 1,000 calls; the volume counts documents, so the estimate assumes DOCS per call
    const MIN = 3, MAX = 7;   // volume slider spans 10^3 .. 10^7 a month
    const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const st = { plan: 1, v: 5, verify: false, shown: 0, auto: !still };
    const fmtN = (n) => n >= 1e6 ? (n / 1e6).toFixed(n >= 1e7 ? 0 : 1).replace(/\.0$/, '') + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'k' : String(Math.round(n));
    const money = (x) => x >= 1000 ? '$' + Math.round(x).toLocaleString('en-GB') : '$' + x.toFixed(2);
    const build = (root) => {
      root.innerHTML = '<div class="pc-top" role="tablist" aria-label="Plan">' + PL.map((p, i) => '<button type="button" role="tab" class="pc-plan" data-i="' + i + '"><span class="mono">' + String.fromCharCode(65 + i) + ' · ' + p.k + '</span><b>$' + p.rate.toFixed(2) + '</b><small>per 1,000 ' + p.unit + '</small></button>').join('') + '</div>' +
        '<div class="pc-body"><div class="pc-ctrl">' +
        '<div class="pc-lab"><span class="mono">Monthly volume</span><span class="pc-vol" id="pc-vol"></span></div>' +
        '<input class="pc-range" id="pc-range" type="range" min="' + MIN + '" max="' + MAX + '" step="0.01" aria-label="Monthly volume">' +
        '<div class="pc-ticks"><span>1k</span><span>10k</span><span>100k</span><span>1M</span><span>10M</span></div>' +
        '<div class="pc-chips">' + [4, 5, 6, 7].map((e) => '<button type="button" class="pc-chip" data-v="' + e + '">' + fmtN(Math.pow(10, e)) + ' / mo</button>').join('') + '</div>' +
        '<label class="pc-tog" id="pc-tog"><input type="checkbox" id="pc-verify" aria-describedby="pc-hint">Verify mode <span class="mono" style="margin-left:auto">+$0.50 / 1k calls</span></label>' +
        '<p class="pc-hint" id="pc-hint">Answers from documents are always marked check without it. With it, they can be marked trust.</p>' +
        '<label class="pc-tog"><input type="checkbox" id="pc-auto">Auto-slide <span class="mono" style="margin-left:auto" id="pc-auto-l"></span></label>' +
        '</div><div class="pc-out" aria-live="polite">' +
        '<p class="mono">Your bill</p><p class="pc-big" id="pc-big"></p><p class="pc-sub" id="pc-sub"></p>' +
        '<div class="pc-dims">' + PL.map((p, i) => '<div class="pc-dim" id="pc-d' + i + '"><span>' + p.name + '</span><div class="pc-rule"><i id="pc-r' + i + '"></i></div><span id="pc-c' + i + '"></span></div>').join('') + '</div>' +
        '<div class="pc-fuel"><span>$10 of credit lasts</span><b id="pc-fuel"></b></div>' +
        '</div></div><p class="pc-desc" id="pc-desc"></p>' +
        '<p class="pc-desc">To add credit, <a href="/signup">create an account</a> and request it from your dashboard. We will contact you to arrange payment.</p>';
      root.querySelectorAll('.pc-plan').forEach((b) => b.addEventListener('click', () => { st.plan = +b.dataset.i; render(); }));
      root.querySelector('#pc-range').addEventListener('input', (e) => { st.v = +e.target.value; st.auto = false; render(); });
      root.querySelector('#pc-auto').addEventListener('change', (e) => { st.auto = e.target.checked; if (st.auto) st.t0 = performance.now() - Math.asin(Math.max(-1, Math.min(1, (st.v - 5) / 2))) / (2 * Math.PI / 16) * 1000; render(); });
      root.querySelectorAll('.pc-chip').forEach((b) => b.addEventListener('click', () => { st.v = +b.dataset.v; st.auto = false; render(); }));
      root.querySelector('#pc-verify').addEventListener('change', (e) => { st.verify = e.target.checked; render(); });
    };
    const cost = (i, n) => n / 1000 * (PL[i].rate + (i === 1 && st.verify ? VERIFY : 0));
    let target = 0, raf = null;
    const tick = () => {
      st.shown += (target - st.shown) * 0.18; if (Math.abs(target - st.shown) < 0.005) st.shown = target;
      const el = document.getElementById('pc-big'); if (el) el.innerHTML = money(st.shown) + '<small>/ month</small>';
      raf = st.shown !== target && this.alive ? requestAnimationFrame(tick) : null;
    };
    const render = () => {
      const root = document.getElementById('lim-price'); if (!root) return;
      if (!root.querySelector('#pc-range')) build(root);
      const n = Math.pow(10, st.v), p = PL[st.plan];
      root.querySelectorAll('.pc-plan').forEach((b, i) => { b.classList.toggle('on', i === st.plan); b.setAttribute('aria-selected', i === st.plan ? 'true' : 'false'); });
      const r = root.querySelector('#pc-range'); r.value = st.v; r.style.setProperty('--p', ((st.v - MIN) / (MAX - MIN) * 100).toFixed(1) + '%');
      root.querySelectorAll('.pc-chip').forEach((b) => b.classList.toggle('on', Math.abs(+b.dataset.v - st.v) < 0.01));
      document.getElementById('pc-vol').textContent = fmtN(n) + ' ' + p.unit.split(' ')[0];
      const ab = document.getElementById('pc-auto'); ab.checked = st.auto; document.getElementById('pc-auto-l').textContent = st.auto ? 'on' : 'off';
      const tg = document.getElementById('pc-tog'), vb = document.getElementById('pc-verify');
      vb.disabled = st.plan !== 1; tg.classList.toggle('dim', st.plan !== 1);
      const costs = PL.map((_, i) => cost(i, n)), mx = Math.max(...costs);
      costs.forEach((c, i) => {
        document.getElementById('pc-d' + i).classList.toggle('on', i === st.plan);
        document.getElementById('pc-r' + i).style.width = (6 + 94 * c / mx).toFixed(1) + '%';
        document.getElementById('pc-c' + i).textContent = money(c);
      });
      document.getElementById('pc-sub').textContent = fmtN(n) + ' ' + p.unit + ' a month' + (st.plan === 1 && st.verify ? ', ' + DOCS + ' per call' : '') + ' · prepaid, no subscription';
      const per = p.rate + (st.plan === 1 && st.verify ? VERIFY : 0);
      document.getElementById('pc-fuel').textContent = fmtN(10 / per * 1000) + ' ' + p.unit;
      document.getElementById('pc-desc').textContent = p.what + (st.plan === 1 ? ' Verify mode adds $0.50 per 1,000 calls; the estimate assumes ' + DOCS + ' documents per call.' : '') + ' A call your balance can\'t cover is refused before anything runs.';
      target = costs[st.plan]; if (!raf) raf = requestAnimationFrame(tick);
    };
    const boot = () => { if (!this.alive) return; const root = document.getElementById('lim-price'); if (root && !root.querySelector('#pc-range')) render(); setTimeout(boot, 500); };
    // auto-slide: the volume eases back and forth across the range until the visitor takes over
    st.t0 = performance.now() - 4000;
    const drive = (now) => {
      if (!this.alive) return;
      const root = document.getElementById('lim-price');
      if (st.auto && root) { if (this.seen(root)) { st.v = 5 + 2 * Math.sin((now - st.t0) / 1000 * 2 * Math.PI / 16); render(); } }
      requestAnimationFrame(drive);
    };
    render(); boot(); requestAnimationFrame(drive);
  }
  startScroll() {
    // Scroll choreography: sections stack over one another, earlier ones sink and dim,
    // panels open out of a rounded window as they arrive, text rises in, big words pan sideways.
    const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const SEL = 'section.field, section.stmt, section.stats, section.posters, section.results, section.how, section.uses, section.blueprint, section.faq, section.final';
    const clamp = (x) => Math.max(0, Math.min(1, x));
    const flatQ = window.matchMedia(FLAT);
    let secs = [], pans = [], pars = [], io = null, lastH = 0, flat = false;
    const setup = () => {
      secs = Array.from(document.querySelectorAll(SEL));
      if (!secs.length) return false;
      secs.forEach((el, i) => { el.classList.add('stk'); if (i > 0) el.classList.add('over'); el.style.zIndex = String(i + 1); });
      pans = Array.from(document.querySelectorAll('.bx, #lim-pipe, .code, #lim-price, .orbit-stage, .poster-grid'));
      pans.forEach((el) => el.classList.add('pan'));
      pars = Array.from(document.querySelectorAll('.ghostword, .field-word, .big, .stat'));
      const rv = document.querySelectorAll('.h2, .h2xl, .lede, .eyebrow, .stats-grid > div, .works, .bx-honest, .note, .cta-row, .head-row > p');
      if (!still && 'IntersectionObserver' in window) {
        io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { threshold: 0.12 });
        rv.forEach((el, i) => { el.classList.add('rv'); el.style.transitionDelay = ((i % 4) * 0.08).toFixed(2) + 's'; io.observe(el); });
      }
      return true;
    };
    const tops = () => {
      const vh = window.innerHeight; flat = flatQ.matches; lastH = vh;
      // on phones only the hero stays pinned, behind the section that flows out of it (landing.css)
      secs.forEach((el) => { el.style.top = flat ? '0px' : Math.min(0, vh - el.offsetHeight) + 'px'; });
      if (flat) secs.concat(pans).forEach((el) => { el.style.transform = ''; el.style.clipPath = ''; el.style.removeProperty('--dim'); });
    };
    let ready = false;
    const frame = () => {
      if (!this.alive) return;
      if (!ready) { ready = setup(); if (ready) tops(); }
      if (ready) {
        const vh = window.innerHeight;
        if (vh !== lastH || flatQ.matches !== flat) tops();
        // a section is covered once the next one reaches the top of the screen; the second is see-through, so the hero waits for the third
        this.covered = new Set(secs.filter((el, i) => { const nx = secs[i ? i + 1 : 2]; return nx && nx.getBoundingClientRect().top <= 0; }));
        // only choreograph when the page actually scrolls (not when the whole page is laid out at full height, as on the design canvas)
        const scrolls = document.documentElement.scrollHeight > vh * 1.5 && vh < 2400;
        if (!scrolls && this.choreo !== false) { secs.concat(pans, pars).forEach((el) => { el.style.transform = ''; el.style.clipPath = ''; el.style.removeProperty('--dim'); }); }
        this.choreo = scrolls;
        // the hero runs into the next section: its words scroll away with the page, its grid and particles stay behind both
        const flow = !still && scrolls, hero = secs[0].getBoundingClientRect(), past = flow ? Math.max(0, Math.min(hero.height, hero.bottom - secs[1].getBoundingClientRect().top)) : 0;
        secs[0].classList.toggle('flow', flow); secs[1].classList.toggle('flow', flow);
        secs[0].querySelectorAll('.field-foot, .field-col').forEach((el) => { el.style.transform = past ? 'translateY(' + (-past * 1.25).toFixed(1) + 'px)' : ''; el.style.opacity = (1 - clamp((past / hero.height - 0.3) / 0.5)).toFixed(3); });
        const cv = document.getElementById('lim-field'), q = past / hero.height;
        if (cv) { cv.style.visibility = this.covered.has(secs[0]) ? 'hidden' : ''; cv.style.opacity = (1 - 0.72 * q).toFixed(3); cv.style.transform = q ? 'translateY(' + (-past * 0.22).toFixed(1) + 'px)' : ''; }
        if (!still && scrolls) {
          // stacking: as the next section comes up over this one, this one sinks back and dims
          for (let i = 1; i < secs.length && !flat; i++) {
            const nx = secs[i + 1];
            const p = nx ? clamp(1 - nx.getBoundingClientRect().top / vh) * clamp(window.scrollY / (vh * 0.35)) : 0;
            const el = secs[i];
            el.style.setProperty('--dim', p.toFixed(3));
            el.style.transform = p > 0 && i > 1 ? 'scale(' + (1 - 0.06 * p).toFixed(4) + ')' : '';
          }
          // panels open out of a rounded window and settle as they arrive
          if (!flat) pans.forEach((el) => {
            const r = el.getBoundingClientRect();
            const p = clamp((vh - r.top) / (vh * 0.75)), e = 1 - Math.pow(1 - p, 3);
            const ins = (1 - e) * 9;
            el.style.clipPath = e < 0.999 ? 'inset(' + ins.toFixed(2) + '% ' + (ins * 0.8).toFixed(2) + '% ' + ins.toFixed(2) + '% ' + (ins * 0.8).toFixed(2) + '% round 28px)' : '';
            el.style.transform = e < 0.999 ? 'translateY(' + ((1 - e) * 80).toFixed(1) + 'px) scale(' + (0.94 + 0.06 * e).toFixed(4) + ')' : '';
          });
          // big words pan sideways, headline type drifts at its own speed
          pars.forEach((el) => {
            const r = el.getBoundingClientRect(), c = (r.top + r.height / 2 - vh / 2) / vh;
            if (Math.abs(c) > 1.6) return;
            if (el.classList.contains('ghostword')) {
              // the last one never reaches mid-screen: centre it where the page ends
              const root = document.documentElement, g = el.classList.contains('ghost-b') ? Math.min(1, (root.scrollHeight - innerHeight - scrollY) / innerHeight) : c;
              el.style.transform = 'translateX(calc(-50% + ' + (g * 22).toFixed(2) + 'vw))';
            }
            else if (el.classList.contains('field-word')) el.style.transform = 'translateY(' + (-Math.max(0, c) * 90).toFixed(1) + 'px)';
            else el.style.transform = 'translateX(' + (c * -60).toFixed(1) + 'px)';
          });
        }
      }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }
  startBench() {
    this.setState({ sel: 0, prog: 0, auto: true });
    const t0 = { v: performance.now() };
    this.benchT0 = t0;
    this.benchTimer = setInterval(() => {
      if (!this.alive || !this.state.auto) return;
      const chart = document.getElementById('results'); if (chart && !this.seen(chart)) return;
      const p = (performance.now() - this.benchT0.v) / 6000;
      if (p >= 1) { this.benchT0.v = performance.now(); this.setState({ sel: ((this.state.sel || 0) + 1) % 3, prog: 0 }); }
      else this.setState({ prog: p });
    }, 120);
  }
  renderVals() {
    const D = [
      { n: 'Uncertain claims', l: [80, 0.91], o: [59, 23.43], g: [61, 3.69] },
      { n: 'Real-world sourcing', l: [67, 1.27], o: [56, 43.57], g: [57, 10.87] },
      { n: 'Arithmetic over conflicting figures', l: [91, 0.38], o: [69, 30.35], g: [67, 9.23] },
    ];
    const sel = this.state && this.state.sel != null ? this.state.sel : 2, d = D[sel];
    const auto = !this.state || this.state.auto !== false, prog = this.state && this.state.prog != null ? this.state.prog : 1;
    const X = (c) => 60 + (Math.log10(c) - Math.log10(0.25)) / (Math.log10(60) - Math.log10(0.25)) * 560;
    const Y = (a) => 380 - (a - 50) / 45 * 350;
    const money = (c) => '$' + c.toFixed(2);
    const pick = (i) => () => { clearInterval(this.benchTimer); this.setState({ sel: i, auto: false, prog: 1 }); };
    const best = Math.max(d.o[0], d.g[0]);
    const lx = X(d.l[1]), ly = Y(d.l[0]), ox = X(d.o[1]), oy = Y(d.o[0]);
    const mx = (lx + ox) / 2 + 20, my = oy - 20;
    const v = { accent: this.props.accent ?? '#FFFFFF' };
    [0, 1, 2].forEach((i) => { v['c' + i] = i === sel ? 'on' : ''; v['s' + i] = i === sel ? 'true' : 'false'; v['p' + i] = i === sel ? (auto ? prog : 1).toFixed(3) : '0'; v['pick' + i] = pick(i); });
    [0.3, 1, 3, 10, 30].forEach((c, i) => { v['gx' + i] = X(c).toFixed(1); });
    return Object.assign(v, {
      lX: lx.toFixed(1), lY: ly.toFixed(1), oX: ox.toFixed(1), oY: oy.toFixed(1), gX: X(d.g[1]).toFixed(1), gY: Y(d.g[0]).toFixed(1),
      arrow: 'M' + (ox - 12).toFixed(1) + ' ' + oy.toFixed(1) + ' Q' + mx.toFixed(1) + ' ' + my.toFixed(1) + ' ' + (lx + 12).toFixed(1) + ' ' + (ly + 18).toFixed(1),
      lTag: d.l[0] + '% · ' + money(d.l[1]),
      gain: d.l[0] - best, cheaper: Math.round(d.o[1] / d.l[1]),
      lA: d.l[0], oA: d.o[0], gA: d.g[0], lC: money(d.l[1]), oC: money(d.o[1]), gC: money(d.g[1]),
      lW: d.l[0], oW: d.o[0], gW: d.g[0],
      chartLabel: d.n + ': DeepSeek plus LIMINAL ' + d.l[0] + '% at ' + money(d.l[1]) + ' per 1,000; Claude Opus 5.5 ' + d.o[0] + '% at ' + money(d.o[1]) + '; GPT-6.1 Sol ' + d.g[0] + '% at ' + money(d.g[1]) + '.',
    });
  }
}
