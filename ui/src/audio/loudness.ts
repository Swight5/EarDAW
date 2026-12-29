/** Loudness and true peak as in ITU-R BS.1770-4 and EBU R 128. Used by the meter on the audio thread. */

type Biquad = readonly [b0: number, b1: number, b2: number, a1: number, a2: number];

/** The two filters of the K-weighting for any sample rate. At 48 kHz they are those printed in the standard. */
export function kWeighting(rate: number): readonly [Biquad, Biquad] {
  const shelf = (): Biquad => {
    const k = Math.tan((Math.PI * 1681.974450955533) / rate), q = 0.7071752369554196;
    const vh = 10 ** (3.999843853973347 / 20), vb = vh ** 0.4996667741545416, a0 = 1 + k / q + k * k;
    return [(vh + (vb * k) / q + k * k) / a0, (2 * (k * k - vh)) / a0, (vh - (vb * k) / q + k * k) / a0, (2 * (k * k - 1)) / a0, (1 - k / q + k * k) / a0];
  };
  const pass = (): Biquad => {
    const k = Math.tan((Math.PI * 38.13547087602444) / rate), q = 0.5003270373238773, a0 = 1 + k / q + k * k;
    return [1, -2, 1, (2 * (k * k - 1)) / a0, (1 - k / q + k * k) / a0];
  };
  return [shelf(), pass()];
}

const PHASES = 4, TAPS = 12;

/** A windowed sinc cut into four phases: the samples that lie between the samples. */
const between: Float64Array[] = Array.from({ length: PHASES }, (_, p) => {
  const h = new Float64Array(TAPS);
  let sum = 0;
  for (let i = 0; i < TAPS; i++) {
    const t = i - (TAPS / 2 - 1) - p / PHASES, w = 0.5 + 0.5 * Math.cos((Math.PI * t) / (TAPS / 2));
    h[i] = (t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t)) * Math.max(0, w);
    sum += h[i]!;
  }
  return h.map((x) => x / sum);
});

const lufs = (power: number) => (power > 0 ? -0.691 + 10 * Math.log10(power) : -Infinity);
export const db = (x: number) => (x > 0 ? 20 * Math.log10(x) : -Infinity);

export interface Reading {
  momentary: number;
  shortTerm: number;
  integrated: number;
  /** Since the last reading, per channel, in dBTP. */
  peak: [number, number];
  /** Since `reset`. */
  highest: number;
  /** 1: both sides the same, 0: unrelated, -1: opposite. */
  correlation: number;
}

export class Loudness {
  private readonly filters: readonly [Biquad, Biquad];
  private readonly hop: number;
  private readonly state = [new Float64Array(4), new Float64Array(4)];
  private readonly past = [new Float64Array(TAPS), new Float64Array(TAPS)];
  private at = 0;
  private power = 0;
  private filled = 0;
  private hops: number[] = [];
  /** Powers of the 400 ms blocks in steps of 0.1 LU, so that an hour costs no more than a minute. */
  private readonly count = new Float64Array(1000);
  private readonly total = new Float64Array(1000);
  private readonly top: [number, number] = [0, 0];
  private highest = 0;
  private lr = 0;
  private ll = 0;
  private rr = 0;

  constructor(rate: number) {
    this.filters = kWeighting(rate);
    this.hop = Math.round(rate / 10);
  }

  reset() {
    this.hops = [];
    this.count.fill(0);
    this.total.fill(0);
    this.power = this.filled = this.highest = 0;
    this.state.forEach((s) => s.fill(0));
  }

  push(left: Float32Array, right: Float32Array) {
    const [f1, f2] = this.filters, sides = [left, right];
    for (let i = 0; i < left.length; i++) {
      this.at = (this.at + 1) % TAPS;
      for (let c = 0; c < 2; c++) {
        const x = sides[c]![i]!, s = this.state[c]!, past = this.past[c]!;
        // transposed direct form II, twice
        const y = f1[0] * x + s[0]!;
        s[0] = f1[1] * x - f1[3] * y + s[1]!;
        s[1] = f1[2] * x - f1[4] * y;
        const z = f2[0] * y + s[2]!;
        s[2] = f2[1] * y - f2[3] * z + s[3]!;
        s[3] = f2[2] * y - f2[4] * z;
        this.power += z * z;
        past[this.at] = x;
        for (let p = 0; p < PHASES; p++) {
          const h = between[p]!;
          let v = 0;
          for (let k = 0, j = this.at + 1; k < TAPS; k++, j++) v += h[k]! * past[j >= TAPS ? j - TAPS : j]!;
          if (v < 0) v = -v;
          if (v > this.top[c]!) this.top[c] = v;
        }
      }
      const l = left[i]!, r = right[i]!;
      this.lr += l * r;
      this.ll += l * l;
      this.rr += r * r;
      if (++this.filled === this.hop) this.step();
    }
  }

  private step() {
    this.hops.push(this.power / this.hop);
    if (this.hops.length > 30) this.hops.shift();
    this.power = this.filled = 0;
    if (this.hops.length < 4) return;
    const p = this.mean(4), l = lufs(p);
    if (l < -70) return;
    const bin = Math.min(999, Math.floor((l + 70) * 10));
    this.count[bin]! += 1;
    this.total[bin]! += p;
  }

  private mean(n: number) {
    const last = this.hops.slice(-n);
    return last.length ? last.reduce((a, b) => a + b, 0) / last.length : 0;
  }

  private gated(from: number) {
    let n = 0, sum = 0;
    for (let i = Math.max(0, from); i < 1000; i++) {
      n += this.count[i]!;
      sum += this.total[i]!;
    }
    return n ? sum / n : 0;
  }

  read(): Reading {
    const all = this.gated(0), gate = Math.ceil((lufs(all) - 10 + 70) * 10), same = Math.sqrt(this.ll * this.rr);
    this.highest = Math.max(this.highest, this.top[0], this.top[1]);
    const out: Reading = {
      momentary: lufs(this.mean(4)), shortTerm: lufs(this.mean(30)), integrated: all ? lufs(this.gated(gate)) : -Infinity,
      peak: [db(this.top[0]), db(this.top[1])], highest: db(this.highest), correlation: same > 1e-9 ? this.lr / same : 0,
    };
    this.top[0] = this.top[1] = this.lr = this.ll = this.rr = 0;
    return out;
  }
}
