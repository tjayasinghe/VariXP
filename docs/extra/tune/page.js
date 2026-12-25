/* What "Tune a star" draws and how it answers the pointer. The numbers come from tune.js. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const kit = Tune.open(TUNE_DATA);
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const INK = "#eef1f4", QUIET = "#a3abb5", LINE = "#30363d", BAD = "#ff7b72";
  const NARROWEST = 20; // nm, about what the spectra can tell apart
  const WEAK = [636, 680]; // nm, where BP hands over to RP
  const CYCLE = 9; // s on the screen
  const FONT = getComputedStyle(document.body).fontFamily;
  const START = { now: [750, 900], held: [400, 500] };

  const state = { star: null, band: null, held: null, phase: 0, playing: !calm, pointer: null };
  // What was asked for. A star without light there shows the nearest window, and the next one the wish again.
  const wish = { band: null, held: null };
  let drawn = {}; // what the current star and passband give, worked out once per change

  // ---------------------------------------------------------------- colours of light

  const ANCHORS = [ // nm, and roughly how that light looks. Beyond 700 nm the eye sees nothing: it fades to grey.
    [380, "7a55d8"], [420, "7a5ff0"], [455, "4f7bff"], [480, "36a3f5"], [500, "25c4be"], [530, "4fd070"],
    [565, "c3da4a"], [585, "f5cc3c"], [605, "f8a243"], [640, "f2664c"], [690, "d9515a"], [770, "bd6a72"],
    [860, "a5838a"], [1000, "95908f"],
  ].map(([w, hex]) => [w, [0, 2, 4].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2)]);

  function light(w) {
    let i = 0;
    while (i < ANCHORS.length - 2 && w > ANCHORS[i + 1][0]) i++;
    const [a, from] = ANCHORS[i], [b, to] = ANCHORS[i + 1], t = Math.min(Math.max((w - a) / (b - a), 0), 1);
    return from.map((v, k) => v + t * (to[k] - v));
  }
  const css = (rgb, alpha = 1) =>
    `rgba(${rgb.map((v) => Math.round(255 * Math.min(Math.max(v, 0), 1) ** (1 / 2.2))).join(",")},${alpha})`;

  /** The colour of all the light in a passband, bright enough to read on black. */
  function colourOf(band) {
    const sum = [0, 0, 0];
    kit.grid.forEach((w, i) => light(w).forEach((v, k) => (sum[k] += v * band.weight[i])));
    const top = Math.max(...sum);
    return sum.map((v) => (v / top) * 0.9);
  }

  /** Colour of a star's light at full brightness. Screens cannot show negative light, so clip it. */
  function pure(rgb) {
    const clipped = rgb.map((v) => Math.max(v, 0)), top = Math.max(...clipped);
    return clipped.map((v) => v / top);
  }

  /** The passband as drawn. VariXP recovers a filter from a few integrals, which leaves ripples finer than
      the spectra can tell apart. They do not change a light curve, so they are smoothed away here. */
  function outline(band) {
    if (isFree(band)) return band.weight;
    if (!band.shown) {
      const reach = Math.round(30 / kit.step), kernel = [];
      for (let j = -reach; j <= reach; j++) kernel.push(Math.exp(-2.77 * ((j * kit.step) / 25) ** 2));
      const smooth = band.weight.map((_, i) => kernel.reduce((sum, k, j) => sum + k * (band.weight[i + j - reach] || 0), 0));
      const top = Math.max(...smooth);
      band.shown = smooth.map((v) => v / top);
    }
    return band.shown;
  }

  // ---------------------------------------------------------------- words

  const SUPER = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const raised = (n) => String(n).replace(/./g, (c) => SUPER[c]);
  const minus = (text) => text.replace("-", "−");
  const duration = (days) => (days < 1 ? `${(24 * days).toFixed(1)} hours` : `${days.toFixed(2)} days`);
  const mag = ([v, lo, hi]) => `<span>varies by</span> <b>${v.toFixed(2)} mag</b> <span>(${minus(lo.toFixed(2))} to ${minus(hi.toFixed(2))})</span>`;
  const python = (band) => (Array.isArray(band.varixp) ? `(${band.varixp.join(", ")})` : `"${band.varixp}"`);
  const pythonLine = () => `${state.star.code}.lightcurves([${python(state.band)}])`;
  const date = (days) => new Date(Date.UTC(2010, 0, 1) + days * 864e5).toISOString().slice(0, 16).replace("T", " ");

  // ---------------------------------------------------------------- state

  const isFree = (band) => Array.isArray(band.varixp);
  const encode = (band) => (isFree(band) ? band.varixp.join("-") : band.name.replace(" ", "-"));
  function decode(text) {
    const range = /^(\d+)-(\d+)$/.exec(text || "");
    if (range) return kit.window(+range[1], +range[2]);
    return kit.filters.find((f) => f.name.replace(" ", "-") === text) || null;
  }

  /** A window that this star has light for, at least as wide as the spectra can resolve. */
  function clamp(lo, hi) {
    const [from, to] = state.star.range;
    if (hi < lo) [lo, hi] = [hi, lo];
    const width = Math.min(Math.max(hi - lo, NARROWEST), to - from);
    lo = Math.min(Math.max(lo, from), to - width);
    return [Math.round(lo), Math.round(lo + width)];
  }
  /** A filter that lies in the dark part of this star's spectrum measures light that leaked in. */
  const covered = (f) => {
    const share = state.star.through(f).share;
    let dark = 0;
    kit.grid.forEach((w, i) => { if (w < state.star.range[0] || w > state.star.range[1]) dark += share[i]; });
    return dark < 0.05;
  };

  let saving = 0;
  function remember() {
    clearTimeout(saving);
    saving = setTimeout(() => {
      const parts = [`star=${state.star.key}`, `band=${encode(state.band)}`];
      if (state.held) parts.push(`held=${encode(state.held)}`);
      history.replaceState(null, "", `#${parts.join("&")}`);
    }, 250);
  }

  function setStar(key, bands = {}) {
    state.star = kit.star(key);
    const [now, held] = [decode(bands.band) || wish.band, decode(bands.held) || wish.held];
    const allowed = (band, start) =>
      band && !isFree(band) && covered(band) ? band : kit.window(...clamp(...(band && isFree(band) ? band.varixp : start)));
    state.held = allowed(held, START.held);
    state.band = allowed(now, START.now);
    state.pointer = null;
    $("tip").hidden = true;
    const s = state.star;
    if (!s.limits) prepare(s);
    document.querySelectorAll(".stars button").forEach((b) => {
      b.setAttribute("aria-pressed", b.dataset.key === key);
      if (b.dataset.key === key) b.parentNode.scrollLeft = b.offsetLeft - b.parentNode.offsetLeft - 40; // on a phone
    });
    document.querySelectorAll(".filters button[data-name]").forEach((b) => {
      const f = kit.filter(b.dataset.name), ok = covered(f);
      b.hidden = !ok;
    });
    $("name").textContent = s.name;
    $("text").textContent = s.text;
    $("drawing").textContent = s.drawing;
    const what = s.coordinate === "Orbital phase" ? "One orbit takes" : s.real_period ? "One pulse takes" : "A made-up period of";
    $("pace").textContent = `${what} ${duration(s.period)}`;
    const v = s.verdict;
    $("verdict").className = v.supported ? "" : "bad";
    $("verdict").textContent = v.supported
      ? `The change of colour is supported (p\u00a0=\u00a0${v.p}): it predicts visits that the fit has not seen.`
      : `No change of colour is supported (p\u00a0=\u00a0${v.p}). Do not trust the curve.`;
    $("disc").setAttribute("aria-label", `Drawing of ${s.name}. ${s.drawing}`);
    retune(state.band, true);
    hold(state.held);
    Object.assign(wish, { band: now, held });
  }

  /** The axis limits of a star stay the same for every window, so that depths can be compared. */
  function prepare(s) {
    const [from, to] = s.range;
    let low = Infinity, high = -Infinity;
    for (let w = from; w + 60 <= to; w += 40) {
      const band = kit.window(w, w + 60), c = s.curve(band), p = s.points(band);
      const seen = Array.from(p.flux).filter((f, i) => Number.isFinite(f) && p.used[i]).sort((a, b) => a - b);
      low = Math.min(low, ...c.low, Tune.percentile(seen, 0.02));
      high = Math.max(high, ...c.high, Tune.percentile(seen, 0.98));
    }
    const room = Math.max(0.05 * (high - low), 0.004);
    s.limits = [low - room, high + room];
    s.shapes = Array.from(s.a.phase, (p) => s.shapeAt(p));
    s.rgb = s.shapes.map((f) => s.colour(f));
    s.brightness = s.rgb.map((c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
    s.most = Math.max(...s.brightness);
    const sums = s.shapes.map((f) => f.reduce((a, b) => a + b, 0));
    s.top = s.shapes[sums.indexOf(Math.max(...sums))];
    s.intervals = new Map();
    // Where the brightest and the faintest spectrum are furthest apart there is room for a label.
    const faint = s.shapes[sums.indexOf(Math.min(...sums))];
    const gaps = s.top.map((v, i) => (Math.abs(kit.grid[i] - 710) < 190 ? v - faint[i] : -1));
    s.labelled = gaps.indexOf(Math.max(...gaps));
    const inside = s.top.filter((_, i) => kit.grid[i] >= kit.range[0] && kit.grid[i] <= kit.range[1]);
    s.peak = 1.06 * inside.reduce((a, b) => Math.max(a, b), 0);
    if (s.orbit) s.both = s.pair();
  }

  function retune(band, quietly) {
    state.band = wish.band = band;
    const s = state.star, colour = colourOf(band);
    drawn.curve = s.curve(band);
    drawn.points = s.points(band);
    drawn.colour = colour;
    document.documentElement.style.setProperty("--light", css(colour));
    $("now-name").textContent = band.name;
    $("now").innerHTML = mag(drawn.curve.amplitude);
    $("code").textContent = pythonLine();
    const [lo, hi] = band.window, messy = Math.min(hi, WEAK[1]) - Math.max(lo, WEAK[0]);
    $("note").textContent = messy > 0.15 * (hi - lo)
      ? "Part of this light lies between 636 and 680 nm. Gaia’s two spectra meet there, and the calibration is weakest."
      : "";
    document.querySelectorAll(".filters button").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.name ? b.dataset.name === band.name : isFree(band)));
    place();
    if (!quietly) remember();
  }

  function hold(band) {
    state.held = wish.held = band;
    drawn.held = state.star.curve(band);
    drawn.heldColour = colourOf(band);
    $("key-held").style.borderColor = css(drawn.heldColour);
    $("held-name").textContent = `${band.name}, held`;
    $("held").innerHTML = mag(drawn.held.amplitude);
  }

  // ---------------------------------------------------------------- the plot

  const plot = $("plot"), pen = plot.getContext("2d");
  const box = { left: 54, right: 14, top: 26 };

  function fit(canvas, context) {
    const scale = Math.min(devicePixelRatio || 1, 2.5), w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
    }
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, w, h);
    return [w, h];
  }

  function layout() {
    const w = plot.clientWidth, h = plot.clientHeight, gap = 78, foot = 42;
    const free = h - box.top - gap - foot;
    const base = box.top + 0.52 * free, top = base + gap, bottom = h - foot;
    const x0 = box.left, x1 = w - box.right, [a, b] = kit.range;
    return {
      w, h, x0, x1, base, top, bottom,
      nm: (v) => x0 + ((v - a) / (b - a)) * (x1 - x0),
      toNm: (x) => a + ((x - x0) / (x1 - x0)) * (b - a),
      at: (p) => x0 + (p + 0.25) * (x1 - x0),
      toPhase: (x) => (x - x0) / (x1 - x0) - 0.25,
      flux: (v) => base - (Math.max(v, 0) / state.star.peak) * (base - box.top),
      rel: (v) => bottom - ((v - state.star.limits[0]) / (state.star.limits[1] - state.star.limits[0])) * (bottom - top),
    };
  }

  function text(words, x, y, { align = "left", colour = QUIET, size = 13, base = "alphabetic", halo = 0 } = {}) {
    pen.font = `${size}px ${FONT}`;
    pen.textAlign = align;
    pen.textBaseline = base;
    if (halo) { // keeps a line that runs behind the words from crossing them
      pen.strokeStyle = "#000"; pen.lineWidth = halo; pen.lineJoin = "round";
      pen.strokeText(words, x, y);
    }
    pen.fillStyle = colour;
    pen.fillText(words, x, y);
  }

  /** The window as far as the plot shows it: Gaia BP starts bluer. */
  const seen = (band) => band.window.map((w) => Math.min(Math.max(w, kit.range[0]), kit.range[1]));

  function ticks(lo, hi, most) {
    const rough = (hi - lo) / most, ten = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 5, 10].map((k) => k * ten).find((k) => k >= rough), out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
    return [out, Math.max(0, -Math.floor(Math.log10(step) + 1e-9))];
  }

  function trace(x, y, n) {
    pen.beginPath();
    for (let i = 0; i < n; i++) i ? pen.lineTo(x(i), y(i)) : pen.moveTo(x(i), y(i));
  }

  function ribbon(x, low, high, n) {
    trace(x, low, n);
    for (let i = n - 1; i >= 0; i--) pen.lineTo(x(i), high(i));
    pen.closePath();
  }

  function interval(s, index) {
    if (!s.intervals.has(index)) s.intervals.set(index, s.spectrumAt(s.a.phase[index]));
    return s.intervals.get(index);
  }

  function drawPlot() {
    fit(plot, pen);
    const L = layout(), s = state.star, { grid } = kit, [lo, hi] = seen(state.band);
    const first = grid.findIndex((w) => w >= kit.range[0]), n = grid.findIndex((w) => w >= kit.range[1]) - first + 1;
    const x = (i) => L.nm(grid[first + i]), colour = drawn.colour;
    const shape = s.shapeAt(state.phase), step = x(1) - x(0);

    // The light that passes the window falls on the light curve.
    const beam = pen.createLinearGradient(0, L.base, 0, L.bottom);
    beam.addColorStop(0, css(colour, 0.42));
    beam.addColorStop((L.top - L.base) / (L.bottom - L.base), css(colour, 0.13));
    beam.addColorStop(1, css(colour, 0));
    pen.fillStyle = beam;
    pen.beginPath();
    pen.moveTo(L.nm(lo), L.base); pen.lineTo(L.nm(hi), L.base);
    pen.lineTo(L.x1, L.top); pen.lineTo(L.x1, L.bottom); pen.lineTo(L.x0, L.bottom); pen.lineTo(L.x0, L.top);
    pen.fill();

    // The spectrum, bright where the passband lets light through.
    const passes = outline(state.band);
    for (let i = 0; i < n; i++) {
      const y = L.flux(shape[first + i]), pass = passes[first + i];
      // Darker, not transparent: see-through strips would show their seams.
      pen.fillStyle = css(light(grid[first + i]).map((v) => v * (0.2 + 0.8 * pass) ** 2.2));
      pen.fillRect(x(i) - step / 2, y, step + 1, L.base - y);
    }
    const [from, to] = s.range;
    pen.save();
    pen.beginPath();
    if (from > kit.range[0]) pen.rect(L.x0, box.top, L.nm(from) - L.x0, L.base - box.top);
    if (to < kit.range[1]) pen.rect(L.nm(to), box.top, L.x1 - L.nm(to), L.base - box.top);
    pen.rect(L.nm(WEAK[0]), L.base - 9, L.nm(WEAK[1]) - L.nm(WEAK[0]), 9);
    pen.clip();
    pen.strokeStyle = "rgba(0,0,0,0.75)";
    pen.lineWidth = 2;
    pen.beginPath();
    for (let k = L.x0 - L.h; k < L.x1; k += 6) { pen.moveTo(k, L.base); pen.lineTo(k + L.base, 0); }
    pen.stroke();
    pen.restore();

    const index = Math.round((state.phase - Math.floor(state.phase + 0.25) + 0.25) * (s.nPhase - 1));
    const { low, high } = interval(s, Math.min(index, s.nPhase - 1));
    pen.fillStyle = "rgba(238,241,244,0.35)";
    ribbon(x, (i) => L.flux(low[first + i]), (i) => L.flux(high[first + i]), n);
    pen.fill();
    pen.lineJoin = "round";
    pen.lineWidth = 1;
    pen.strokeStyle = "#6b737d";
    trace(x, (i) => L.flux(s.top[first + i]), n);
    pen.stroke();
    pen.lineWidth = 1.75;
    pen.strokeStyle = INK;
    trace(x, (i) => L.flux(shape[first + i]), n);
    pen.stroke();

    // The window itself, or the response of a real filter.
    pen.strokeStyle = INK;
    pen.lineWidth = 1.5;
    if (isFree(state.band)) {
      pen.beginPath();
      for (const w of [lo, hi]) { pen.moveTo(L.nm(w), box.top); pen.lineTo(L.nm(w), L.base); }
      pen.stroke();
    } else {
      pen.setLineDash([2, 3]);
      trace(x, (i) => L.base - passes[first + i] * (L.base - box.top - 6), n);
      pen.stroke();
      pen.setLineDash([]);
    }

    const above = L.flux(shape[s.labelled]) - L.flux(s.top[s.labelled]);
    if (above > 16) {
      const reach = Math.ceil(50 / step), clear = L.flux(Math.max(...s.top.slice(s.labelled - reach, s.labelled + reach + 1)));
      text("at its brightest", L.nm(grid[s.labelled]), clear - 7, { align: "center", size: 12, halo: 5 });
    }

    // Axes of the spectrum.
    pen.strokeStyle = LINE;
    pen.lineWidth = 1;
    pen.beginPath(); pen.moveTo(L.x0, L.base + 0.5); pen.lineTo(L.x1, L.base + 0.5); pen.stroke();
    for (let w = 400; w <= 1000; w += L.w < 480 ? 200 : 100)
      text(w === 1000 ? "1000 nm" : String(w), L.nm(w), L.base + 18, { align: w === 1000 ? "right" : "center" });
    const power = Math.floor(Math.log10(s.peak)), unit = 10 ** power, [marks, digits] = ticks(0, s.peak / unit, 3);
    marks.forEach((v) => text(v.toFixed(digits), L.x0 - 10, L.flux(v * unit), { align: "right", base: "middle" }));
    text(`Flux, 10${raised(power)} W m⁻² nm⁻¹`, L.x0 + 8, 12);
    if (L.nm(from) - L.x0 > 54) text("too dark", (L.x0 + L.nm(from)) / 2, L.base - 10, { align: "center", size: 12 });

    // The light curve.
    const [yMarks, yDigits] = ticks(s.limits[0], s.limits[1], 4);
    pen.strokeStyle = LINE;
    yMarks.forEach((v) => {
      const y = Math.round(L.rel(v)) + 0.5;
      pen.beginPath(); pen.moveTo(L.x0, y); pen.lineTo(L.x1, y); pen.stroke();
      text(v.toFixed(yDigits), L.x0 - 10, y, { align: "right", base: "middle" });
    });
    for (const p of [-0.2, 0, 0.2, 0.4, 0.6]) text(minus(p.toFixed(1)), L.at(p), L.bottom + 18, { align: "center" });
    text(s.coordinate, L.x1, L.bottom + 36, { align: "right" });
    text("Relative flux", L.x0 + 8, L.top - 8);
    if (!s.verdict.supported) text("No change of colour supported", L.x1 - 4, L.top - 8, { align: "right", colour: BAD, size: 14 });

    const p = drawn.points, c = drawn.curve, h = drawn.held, px = (i) => L.at(c.phase[i]);
    pen.save();
    pen.beginPath(); pen.rect(L.x0, L.top, L.x1 - L.x0, L.bottom - L.top); pen.clip();
    pen.fillStyle = css(drawn.heldColour, 0.16);
    ribbon(px, (i) => L.rel(h.low[i]), (i) => L.rel(h.high[i]), s.nPhase); pen.fill();
    pen.fillStyle = css(colour, 0.3);
    ribbon(px, (i) => L.rel(c.low[i]), (i) => L.rel(c.high[i]), s.nPhase); pen.fill();
    pen.strokeStyle = css(drawn.heldColour);
    pen.lineWidth = 1.75; pen.setLineDash([6, 5]);
    trace(px, (i) => L.rel(h.value[i]), s.nPhase); pen.stroke();
    pen.setLineDash([]);
    for (let i = 0; i < p.flux.length; i++) {
      if (!p.used[i] || !Number.isFinite(p.flux[i])) continue;
      const a = L.at(p.phase[i]), b = L.rel(p.flux[i]);
      pen.strokeStyle = css(colour, 0.6);
      pen.lineWidth = 1;
      pen.beginPath(); pen.moveTo(a, L.rel(p.flux[i] - p.error[i])); pen.lineTo(a, L.rel(p.flux[i] + p.error[i])); pen.stroke();
      pen.beginPath(); pen.arc(a, b, state.pointer === i ? 6 : 3.6, 0, 7);
      pen.fillStyle = state.pointer === i ? INK : css(colour.map((v) => 0.7 * v));
      pen.strokeStyle = "#000"; pen.lineWidth = 1.5;
      pen.fill(); pen.stroke();
    }
    for (const [wide, style] of [[4.5, "rgba(0,0,0,0.7)"], [2.5, css(colour)]]) {
      pen.strokeStyle = style;
      pen.lineWidth = wide;
      trace(px, (i) => L.rel(c.value[i]), s.nPhase); pen.stroke();
    }
    pen.restore();

    // Now.
    const wrapped = state.phase - Math.floor(state.phase + 0.25), here = L.at(wrapped);
    const at = Math.min(Math.max(Math.round((wrapped + 0.25) * (s.nPhase - 1)), 0), s.nPhase - 1);
    pen.strokeStyle = INK; pen.lineWidth = 1;
    pen.beginPath(); pen.moveTo(here, L.top); pen.lineTo(here, L.bottom); pen.stroke();
    pen.beginPath(); pen.arc(here, L.rel(c.value[at]), 6, 0, 7);
    pen.fillStyle = css(colour); pen.strokeStyle = INK; pen.lineWidth = 2; pen.fill(); pen.stroke();
  }

  function place() {
    if (!state.star || !plot.clientWidth) return;
    const L = layout(), [lo, hi] = seen(state.band), free = isFree(state.band);
    const set = (el, x, w, now, words) => {
      Object.assign(el.style, { left: `${x}px`, top: `${box.top}px`, height: `${L.base - box.top}px` });
      if (w !== null) el.style.width = `${w}px`;
      el.setAttribute("aria-valuemin", state.star.range[0]);
      el.setAttribute("aria-valuemax", state.star.range[1]);
      el.setAttribute("aria-valuenow", Math.round(now));
      el.setAttribute("aria-valuetext", words);
    };
    set($("whole"), L.nm(lo), L.nm(hi) - L.nm(lo), (lo + hi) / 2, state.band.name);
    set($("left"), L.nm(lo), null, lo, `${Math.round(lo)} nm`);
    set($("right"), L.nm(hi), null, hi, `${Math.round(hi)} nm`);
    $("left").hidden = $("right").hidden = !free;
  }

  // ---------------------------------------------------------------- the star

  const disc = $("disc"), brush = disc.getContext("2d");

  function ball(x, y, r, rgb, level, wide = r) {
    const colour = pure(rgb), at = (k) => css(colour.map((v) => v * level * k));
    const shade = brush.createRadialGradient(0, 0, 0, 0, 0, r);
    // The edge of a star is darker than its middle.
    for (const t of [0, 0.4, 0.65, 0.82, 0.93, 1]) shade.addColorStop(t, at(1 - 0.6 * (1 - Math.sqrt(1 - t * t))));
    brush.save();
    brush.translate(x, y);
    brush.scale(wide / r, 1);
    brush.fillStyle = shade;
    brush.beginPath(); brush.arc(0, 0, r, 0, 7); brush.fill();
    brush.restore();
  }

  function glow(x, y, r, rgb, level) {
    const edge = Math.min(3 * r, x, y, disc.clientWidth - x, disc.clientHeight - y); // it must end within the picture
    if (edge <= r) return;
    const colour = pure(rgb), shade = brush.createRadialGradient(x, y, 0.6 * r, x, y, edge);
    for (const t of [0, 0.15, 0.3, 0.5, 0.75, 1]) shade.addColorStop(t, css(colour, 0.5 * level * (1 - t) ** 3));
    brush.globalCompositeOperation = "lighter";
    brush.fillStyle = shade;
    brush.fillRect(x - edge, y - edge, 2 * edge, 2 * edge);
    brush.globalCompositeOperation = "source-over";
  }

  function along(values, phase, row = 0) {
    const s = state.star, n = s.nPhase, at = (phase - Math.floor(phase + 0.25) + 0.25) * (n - 1);
    const i = Math.min(Math.floor(at), n - 2), t = at - i;
    return values[row * n + i] * (1 - t) + values[row * n + i + 1] * t;
  }

  function drawStar() {
    const [w, h] = fit(disc, brush), s = state.star, size = Math.min(w, h), cx = w / 2, cy = h / 2;
    const i = Math.min(Math.round((state.phase - Math.floor(state.phase + 0.25) + 0.25) * (s.nPhase - 1)), s.nPhase - 1);
    const rgb = s.rgb[i], level = s.brightness[i] / s.most;
    if (s.orbit) {
      const unit = 0.4 * size, [x, y, z] = [0, 1, 2].map((r) => along(s.place, state.phase, r));
      const m = s.orbit.share, luminous = s.both.map((c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]);
      const top = Math.max(...luminous);
      const stars = [
        { x: -(1 - m) * x, y: -(1 - m) * y, z: -z }, { x: m * x, y: m * y, z },
      ].map((o, k) => ({ x: cx + 1.15 * unit * o.x, y: cy - 1.15 * unit * o.y, z: o.z, r: 1.15 * unit * s.orbit.radii[k], rgb: s.both[k], level: luminous[k] / top }));
      stars.forEach((o) => glow(o.x, o.y, o.r, o.rgb, o.level * level));
      stars.sort((a, b) => a.z - b.z).forEach((o) => ball(o.x, o.y, o.r, o.rgb, o.level));
    } else if (s.key === "contact-binary") {
      const turn = 2 * Math.PI * state.phase, apart = 0.36 * size, r = 0.155 * size;
      const wide = r * (1 + 0.16 * Math.abs(Math.sin(turn)));
      const stars = [1, -1].map((side) => ({ x: cx + (side * apart * Math.sin(turn)) / 2, y: cy - (side * 0.1 * apart * Math.cos(turn)) / 2, z: side * Math.cos(turn) }));
      stars.forEach((o) => glow(o.x, o.y, r, rgb, 0.8 * level));
      stars.sort((a, b) => b.z - a.z).forEach((o) => ball(o.x, o.y, r, rgb, 0.95, wide));
    } else {
      const swell = s.radius ? 1 + s.swelling.factor * (along(s.radius, state.phase) - 1) : 1;
      const r = 0.24 * size * swell;
      glow(cx, cy, r, rgb, level);
      ball(cx, cy, r, rgb, 0.35 + 0.65 * level);
    }
  }

  // ---------------------------------------------------------------- pointer and keys

  let sweeping = null;
  const stop = () => { sweeping = null; };

  function grab(el, move) {
    el.addEventListener("pointerdown", (e) => {
      stop();
      el.setPointerCapture(e.pointerId);
      const from = e.clientX, [lo, hi] = state.band.window, L = layout(), perPixel = L.toNm(1) - L.toNm(0);
      const drag = (m) => { move((m.clientX - from) * perPixel, lo, hi); };
      const end = () => { el.removeEventListener("pointermove", drag); };
      el.addEventListener("pointermove", drag);
      el.addEventListener("pointerup", end, { once: true });
      el.addEventListener("pointercancel", end, { once: true });
    });
    el.addEventListener("keydown", (e) => {
      const by = { ArrowLeft: -5, ArrowDown: -5, ArrowRight: 5, ArrowUp: 5, PageDown: -50, PageUp: 50 }[e.key];
      if (!by) return;
      e.preventDefault();
      stop();
      move(e.shiftKey ? 5 * by : by, ...state.band.window);
    });
  }
  const tune = (lo, hi) => retune(kit.window(...clamp(lo, hi)));
  grab($("whole"), (by, lo, hi) => { if (by) tune(lo + by, hi + by); });
  grab($("left"), (by, lo, hi) => tune(Math.min(lo + by, hi - NARROWEST), hi));
  grab($("right"), (by, lo, hi) => tune(lo, Math.max(hi + by, lo + NARROWEST)));

  let scrubbing = false;
  plot.addEventListener("pointerdown", (e) => {
    const L = layout(), r = plot.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (y > L.top - 10) {
      scrubbing = true;
      plot.setPointerCapture(e.pointerId);
      play(false);
      state.phase = Math.min(Math.max(L.toPhase(x), -0.25), 0.7499);
    } else if (y < L.base + 24 && x > L.x0) { // a click on the spectrum brings the window there
      stop();
      const half = isFree(state.band) ? (state.band.window[1] - state.band.window[0]) / 2 : 50;
      tune(L.toNm(x) - half, L.toNm(x) + half);
    }
  });
  plot.addEventListener("pointermove", (e) => {
    const L = layout(), r = plot.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (scrubbing) state.phase = Math.min(Math.max(L.toPhase(x), -0.25), 0.7499);
    const p = drawn.points;
    let best = null, nearest = 18;
    for (let i = 0; i < p.flux.length; i++) {
      if (!p.used[i] || !Number.isFinite(p.flux[i])) continue;
      const d = Math.hypot(L.at(p.phase[i]) - x, L.rel(p.flux[i]) - y);
      if (d < nearest) [best, nearest] = [i, d];
    }
    state.pointer = best;
    plot.style.cursor = y > L.top - 10 ? "col-resize" : "pointer";
    const tip = $("tip");
    tip.hidden = best === null;
    if (best === null) return;
    tip.innerHTML = `<b>${p.flux[best].toFixed(3)} ± ${p.error[best].toFixed(3)}</b><br>${minus(p.phase[best].toFixed(3))} in phase<br>${date(state.star.time[best])}`;
    const px = L.at(p.phase[best]), py = L.rel(p.flux[best]);
    tip.style.left = `${Math.min(Math.max(px + 14, 0), L.w - tip.offsetWidth)}px`;
    tip.style.top = `${Math.max(py - tip.offsetHeight - 12, 0)}px`;
  });
  const release = () => { scrubbing = false; };
  plot.addEventListener("pointerup", release);
  plot.addEventListener("pointercancel", release);
  plot.addEventListener("pointerleave", () => { state.pointer = null; $("tip").hidden = true; });

  function play(on) {
    state.playing = on;
    $("play").textContent = on ? "Pause" : "Play";
  }
  $("play").addEventListener("click", () => play(!state.playing));
  addEventListener("keydown", (e) => {
    if (e.key === " " && !/^(BUTTON|A)$/.test(e.target.tagName)) { e.preventDefault(); play(!state.playing); }
  });

  // ---------------------------------------------------------------- buttons

  function save(name, rows) {
    const s = state.star, band = state.band;
    const head = [
      `# ${s.name}, Gaia DR4 ${s.source_id}, through ${band.name}`,
      `# period ${s.period} d, phase zero at ${s.epoch} (BJD - 2455197.5)${s.real_period ? "" : ". The period is made up"}`,
      `# flux relative to VariXP's steady spectrum of the star. Limits are 68% intervals`,
      `# change of colour ${s.verdict.supported ? "" : "NOT "}supported, p = ${s.verdict.p}`,
      `# VariXP ${kit.version}: ${pythonLine().replace("\n", "; ")}`,
      `# ${kit.credit}`,
    ];
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([[...head, ...rows].join("\n") + "\n"], { type: "text/csv" }));
    link.download = `${s.key}_${encode(band)}_${name}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  $("save-curve").addEventListener("click", () => {
    const c = drawn.curve;
    save("curve", ["phase,flux,flux_low,flux_high",
      ...Array.from(c.phase, (p, i) => [p, c.value[i], c.low[i], c.high[i]].map((v) => v.toFixed(5)).join(","))]);
  });
  $("save-points").addEventListener("click", () => {
    const p = drawn.points, s = state.star, number = (v) => (Number.isFinite(v) ? v.toFixed(5) : "");
    save("points", ["transit_id,time,phase,flux,flux_error,used", ...s.time.map((t, i) =>
      [s.transit_id[i], t.toFixed(6), p.phase[i].toFixed(5), number(p.flux[i]), number(p.error[i]), p.used[i]].join(","))]);
  });
  $("hold").addEventListener("click", () => { hold(state.band); remember(); });
  $("copy").addEventListener("click", async (e) => {
    const button = e.currentTarget;
    try {
      await navigator.clipboard.writeText(`import varixp as vx\n\n${pythonLine()}\n`);
      button.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren($("code"));
      button.textContent = "Press Ctrl+C";
    }
    setTimeout(() => (button.textContent = "Copy Python"), 1600);
  });

  for (const key of kit.names) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.key = key;
    b.append(document.createElement("i"), kit.about(key).name);
    b.addEventListener("click", () => { stop(); setStar(key); remember(); });
    document.querySelector(".stars").append(b);
  }
  const free = document.createElement("button");
  free.type = "button";
  free.textContent = "Free window";
  free.addEventListener("click", () => { stop(); tune(...state.band.window); });
  document.querySelector(".filters").append(free);
  for (const f of kit.filters) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.name = b.textContent = f.name;
    b.addEventListener("click", () => { stop(); retune(f); });
    document.querySelector(".filters").append(b);
  }

  // ---------------------------------------------------------------- start

  const given = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  document.querySelector("main").hidden = false;
  setStar(kit.names.includes(given.star) ? given.star : kit.names[0], given);
  play(state.playing);
  if (!given.band && !calm) { // show once what dragging does
    retune(kit.window(...START.held), true);
    sweeping = { from: START.held, to: START.now, start: performance.now() + 900, last: 3200 };
  }

  // The dots in the list wear each star's own colour. One star per pause, so that the page opens at once.
  const dots = [...document.querySelectorAll(".stars button")];
  (function next() {
    const b = dots.shift();
    if (!b) return;
    const s = kit.star(b.dataset.key);
    b.firstChild.style.background = css(pure(s.colour(s.a.flux)));
    setTimeout(next, 30);
  })();

  new ResizeObserver(place).observe(plot);
  addEventListener("hashchange", () => { // a shared link, opened in a page that is already here
    const next = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
    stop();
    if (kit.names.includes(next.star)) setStar(next.star, next);
  });

  let before = performance.now();
  (function frame(now) {
    const passed = Math.min(Math.max(now - before, 0), 100) / 1000;
    before = now;
    if (state.playing) state.phase = ((state.phase + passed / CYCLE + 0.25) % 1) - 0.25;
    if (sweeping && now > sweeping.start) {
      const t = Math.min((now - sweeping.start) / sweeping.last, 1), ease = t * t * (3 - 2 * t);
      retune(kit.window(...clamp(...sweeping.from.map((v, i) => v + ease * (sweeping.to[i] - v)))), true);
      if (t === 1) sweeping = null;
    }
    drawPlot();
    drawStar();
    requestAnimationFrame(frame);
  })(before);
})();
