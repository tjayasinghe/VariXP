/* The calculation behind "Tune a star": VariXP's light_curve and spectrum_at, repeated for any passband.
   scripts/tune.py packs the data and checks this file against VariXP. Nothing here touches the page. */
(function (root, make) {
  if (typeof module === "object" && module.exports) module.exports = make();
  else root.Tune = make();
})(typeof self === "undefined" ? this : self, function () {
  "use strict";

  function unpack(a) {
    const text = atob(a.data), n = text.length / 2, out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = ((text.charCodeAt(2 * i) | (text.charCodeAt(2 * i + 1) << 8)) << 16) >> 16;
      out[i] = a.log ? Math.exp(v * a.scale + a.shift) : v * a.scale;
    }
    out.shape = a.shape;
    return out;
  }

  /** (n, k) times (k, m), both flat. */
  function multiply(a, b, n, k, m) {
    const out = new Float64Array(n * m);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < k; j++) {
        const x = a[i * k + j];
        for (let l = 0; l < m; l++) out[i * m + l] += x * b[j * m + l];
      }
    return out;
  }

  /** The percentile that numpy gives. `sorted` is in rising order. */
  function percentile(sorted, q) {
    const at = (sorted.length - 1) * q, i = Math.floor(at);
    return sorted[i] + (at - i) * (sorted[Math.min(i + 1, sorted.length - 1)] - sorted[i]);
  }

  /** Straight lines between values on an even grid, flat beyond its ends. */
  function interpolate(x, start, step, values, from, n) {
    const at = (x - start) / step;
    if (at <= 0) return values[from];
    if (at >= n - 1) return values[from + n - 1];
    const i = Math.floor(at);
    return values[from + i] + (at - i) * (values[from + i + 1] - values[from + i]);
  }

  // ------------------------------------------------------------------ colours of light

  /** The eye's response to light of each wavelength (nm): Wyman, Sloan & Shirley 2013, JCGT 2, 1. */
  function eye(w) {
    const g = (m, a, b) => { const t = (w - m) * (w < m ? a : b); return Math.exp(-0.5 * t * t); };
    return [
      0.362 * g(442.0, 0.0624, 0.0374) + 1.056 * g(599.8, 0.0264, 0.0323) - 0.065 * g(501.1, 0.049, 0.0382),
      0.821 * g(568.8, 0.0213, 0.0247) + 0.286 * g(530.9, 0.0613, 0.0322),
      1.217 * g(437.0, 0.0845, 0.0278) + 0.681 * g(459.0, 0.0385, 0.0725),
    ];
  }

  /** Red, green and blue on a screen, before its gamma, from X, Y and Z. */
  function screen(x, y, z) {
    return [
      3.2406 * x - 1.5372 * y - 0.4986 * z,
      -0.9689 * x + 1.8758 * y + 0.0415 * z,
      0.0557 * x - 0.204 * y + 1.057 * z,
    ];
  }

  const planck = (w, t) => 1 / (w ** 5 * (Math.exp(1.4388e7 / (w * t)) - 1));

  // ------------------------------------------------------------------ one star

  class Star {
    constructor(kit, given) {
      Object.assign(this, given);
      this.kit = kit;
      this.a = Object.fromEntries(Object.entries(given.arrays).map(([k, v]) => [k, unpack(v)]));
      delete this.arrays;
      [this.nDraws, this.nTerms, this.k] = this.a.draws.shape;
      this.nPhase = this.a.design.shape[0];
      this.a.phase = Float64Array.from({ length: this.nPhase }, (_, i) => i / (this.nPhase - 1) - 0.25);
      this.nSeen = this.a.seen.length;
      this.pattern = multiply(this.a.design, this.a.coefficients, this.nPhase, this.nTerms, this.k);
      this.patternSeen = multiply(this.a.design_seen, this.a.coefficients, this.nSeen, this.nTerms, this.k);
      if (this.orbit) this.place = unpack(this.orbit.place);
      if (this.swelling) this.radius = unpack(this.swelling.radius);
    }

    /** What the passband does to the steady light: its share of each term, and of each colour. */
    through(band) {
      const { mass, terms } = this.a, n = this.kit.n, share = new Float64Array(n), tau = new Float64Array(this.k);
      let total = 0;
      for (let i = 0; i < n; i++) total += share[i] = band.weight[i] * mass[i];
      for (let m = 0; m < this.k; m++) {
        let sum = 0;
        for (let i = 0; i < n; i++) sum += terms[m * n + i] * band.weight[i];
        tau[m] = sum / total;
      }
      let floor = 0;
      for (let i = 0; i < n; i++) { share[i] /= total; floor += share[i] * this.kit.floor[i]; }
      return { share, tau, floor };
    }

    _apply(rows, n, tau) {
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let sum = 1;
        for (let m = 0; m < this.k; m++) sum += rows[i * this.k + m] * tau[m];
        out[i] = sum;
      }
      return out;
    }

    /** Every draw of the light curve: (n_draws, n_phase), flat. */
    _draws(tau) {
      const { draws, design } = this.a, { nDraws, nTerms, k, nPhase } = this, out = new Float64Array(nDraws * nPhase);
      const c = new Float64Array(nTerms);
      for (let d = 0; d < nDraws; d++) {
        for (let t = 0; t < nTerms; t++) {
          c[t] = 0;
          for (let m = 0; m < k; m++) c[t] += draws[(d * nTerms + t) * k + m] * tau[m];
        }
        for (let p = 0; p < nPhase; p++) {
          let sum = 1;
          for (let t = 0; t < nTerms; t++) sum += design[p * nTerms + t] * c[t];
          out[d * nPhase + p] = sum;
        }
      }
      return out;
    }

    /** The fitted light curve with its 68% band, and the size of the change in magnitudes. */
    curve(band) {
      const { tau } = this.through(band), { nDraws, nPhase } = this;
      const value = this._apply(this.pattern, nPhase, tau), all = this._draws(tau);
      const low = new Float64Array(nPhase), high = new Float64Array(nPhase), column = new Float64Array(nDraws);
      let top = 0, bottom = 0;
      for (let p = 0; p < nPhase; p++) {
        for (let d = 0; d < nDraws; d++) column[d] = all[d * nPhase + p];
        column.sort();
        low[p] = percentile(column, 0.16);
        high[p] = percentile(column, 0.84);
        if (value[p] > value[top]) top = p;
        if (value[p] < value[bottom]) bottom = p;
      }
      // Between two fixed phases: the largest difference within each draw would grow with the noise.
      for (let d = 0; d < nDraws; d++) column[d] = 2.5 * Math.log10(all[d * nPhase + top] / all[d * nPhase + bottom]);
      column.sort();
      const amplitude = [2.5 * Math.log10(value[top] / value[bottom]), percentile(column, 0.16), percentile(column, 0.84)];
      return { phase: this.a.phase, value, low, high, amplitude, top, bottom };
    }

    /** The measured flux of every transit in the passband. NaN where too few good samples cover it. */
    points(band) {
      const { share, tau, floor } = this.through(band), { kit, nSeen } = this, { pwl, ratio, noise, weight } = this.a;
      const model = this._apply(this.patternSeen, nSeen, tau), perBand = pwl.shape[2];
      const total = new Float64Array(nSeen), variance = new Float64Array(nSeen), coverage = new Float64Array(nSeen);
      for (let b = 0; b < 2; b++) {
        const sum = kit.cumulative(share, b);
        const upTo = (u) => interpolate(u, kit.fine[0], kit.fine[1], sum, 0, kit.fine[2]);
        for (let i = 0; i < nSeen; i++)
          for (let s = 0; s < perBand; s++) {
            const at = (b * nSeen + i) * perBand + s;
            if (!weight[at]) continue;
            const part = Math.abs(upTo(pwl[at] + 0.5) - upTo(pwl[at] - 0.5));
            total[i] += part * ratio[at]; // ratio and noise hold the weight already
            variance[i] += (part * noise[at]) ** 2;
            coverage[i] += part * weight[at];
          }
      }
      const flux = new Float64Array(nSeen).fill(NaN), error = new Float64Array(nSeen).fill(NaN);
      for (let i = 0; i < nSeen; i++)
        if (coverage[i] >= kit.coverage) {
          flux[i] = (model[i] * total[i]) / coverage[i];
          error[i] = Math.hypot((model[i] * Math.sqrt(variance[i])) / coverage[i], flux[i] * floor);
        }
      return { phase: this.a.seen, flux, error, used: this.used };
    }

    _designAt(phase) {
      const { design } = this.a, { nTerms, nPhase } = this, out = new Float64Array(nTerms);
      const wrapped = phase - Math.floor(phase + 0.25);
      const at = Math.min(Math.max((wrapped + 0.25) * (nPhase - 1), 0), nPhase - 1.000001);
      const i = Math.floor(at);
      for (let t = 0; t < nTerms; t++)
        out[t] = design[i * nTerms + t] * (1 - at + i) + design[(i + 1) * nTerms + t] * (at - i);
      return out;
    }

    /** Calibrated spectrum at one phase, without its interval. Quick enough for every frame. */
    shapeAt(phase) {
      const { flux, terms, coefficients } = this.a, n = this.kit.n, h = this._designAt(phase);
      const r = multiply(h, coefficients, 1, this.nTerms, this.k), value = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        value[i] = flux[i];
        for (let m = 0; m < this.k; m++) value[i] += r[m] * terms[m * n + i];
      }
      return value;
    }

    /** The same with its 68% interval. */
    spectrumAt(phase) {
      const { flux, flux_error: steady, terms, draws } = this.a, n = this.kit.n, { nDraws, nTerms, k } = this;
      const value = this.shapeAt(phase), h = this._designAt(phase), r = new Float64Array(nDraws * k);
      for (let d = 0; d < nDraws; d++)
        for (let t = 0; t < nTerms; t++)
          for (let m = 0; m < k; m++) r[d * k + m] += h[t] * draws[(d * nTerms + t) * k + m];
      const low = new Float64Array(n), high = new Float64Array(n), column = new Float64Array(nDraws);
      for (let i = 0; i < n; i++) {
        for (let d = 0; d < nDraws; d++) {
          let sum = flux[i];
          for (let m = 0; m < k; m++) sum += r[d * k + m] * terms[m * n + i];
          column[d] = sum;
        }
        column.sort();
        const error = steady[i] * Math.abs(value[i] / (flux[i] || 1));
        low[i] = value[i] - Math.hypot(Math.max(value[i] - percentile(column, 0.16), 0), error);
        high[i] = value[i] + Math.hypot(Math.max(percentile(column, 0.84) - value[i], 0), error);
      }
      return { value, low, high };
    }

    /** Light of a spectrum on a screen: red, green and blue before the gamma. */
    colour(spectrum) {
      const { cone, n } = this.kit;
      let x = 0, y = 0, z = 0;
      for (let i = 0; i < n; i++) {
        const f = Math.max(spectrum[i], 0);
        x += f * cone[3 * i]; y += f * cone[3 * i + 1]; z += f * cone[3 * i + 2];
      }
      return screen(x, y, z);
    }

    /** The colours of both stars of a pair: the measured light, shared out as two glowing spheres would. */
    pair() {
      const { grid, n } = this.kit, { radii, teffs } = this.orbit, flux = this.shapeAt(0.25);
      const light = teffs.map((t, j) => Float64Array.from({ length: n }, (_, i) => radii[j] ** 2 * planck(grid[i], t)));
      return light.map((mine, j) => {
        const c = this.colour(mine.map((v, i) => (flux[i] * v) / (light[0][i] + light[1][i])));
        return c.map((v) => v / radii[j] ** 2); // per unit of the disc
      });
    }
  }

  // ------------------------------------------------------------------ what all stars share

  function open(data) {
    const [start, step, n] = data.grid, grid = Float64Array.from({ length: n }, (_, i) => start + i * step);
    const wavelength = unpack(data.wavelength), [from, to] = data.handover, stars = new Map();
    const kit = {
      grid, n, step, fine: data.fine, coverage: data.coverage, floor: unpack(data.floor), range: data.range,
      credit: data.credit, version: data.version, names: data.stars.map((s) => s.key),
      cone: Float64Array.from({ length: 3 * n }, (_, i) => eye(grid[Math.floor(i / 3)])[i % 3]),
      filters: data.filters.map((f) => ({ ...f, weight: unpack(f.weight) })),
      star(key) {
        if (!stars.has(key)) stars.set(key, new Star(kit, data.stars.find((s) => s.key === key)));
        return stars.get(key);
      },
      about: (key) => data.stars.find((s) => s.key === key),
      /** Equal weight between two wavelengths in nm. */
      window(lo, hi) {
        const weight = grid.map((w) =>
          Math.min(Math.max((Math.min(w + step / 2, hi) - Math.max(w - step / 2, lo)) / step, 0), 1));
        return { name: `${Math.round(lo)}–${Math.round(hi)} nm`, varixp: [Math.round(lo), Math.round(hi)], window: [lo, hi], weight };
      },
      filter(name) {
        const found = kit.filters.find((f) => f.name === name);
        if (!found) throw new Error(`There is no filter ${name}.`);
        return found;
      },
      /** The part of the passband's light that each photometer records below each pseudo-wavelength. */
      cumulative(share, b) {
        const sum = new Float64Array(n + 1), size = data.fine[2], out = new Float64Array(size);
        for (let i = 0; i < n; i++) {
          const rp = Math.min(Math.max((grid[i] - from) / (to - from), 0), 1);
          sum[i + 1] = sum[i] + share[i] * (b ? rp : 1 - rp);
        }
        for (let j = 0; j < size; j++) out[j] = interpolate(wavelength[b * size + j], start - step / 2, step, sum, 0, n + 1);
        return out;
      },
    };
    return kit;
  }

  return { open, percentile, eye, screen };
});
