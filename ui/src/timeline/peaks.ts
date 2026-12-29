/** The outline of a track at every zoom: pairs of the lowest and highest sample of a stretch, each level a quarter as many. */

export const BUCKET = 256; // samples per pair at the finest level, as in render/peaks.py
const STEP = 4;

export class Peaks {
  private levels: Int16Array[];
  readonly loudest: number;

  constructor(finest: Int16Array) {
    this.levels = [finest];
    let from = finest;
    while (from.length > 2 * 512) {
      const n = Math.ceil(from.length / 2 / STEP), to = new Int16Array(2 * n);
      for (let i = 0; i < n; i++) {
        let lo = 32767, hi = -32768;
        for (let j = i * STEP; j < Math.min(from.length / 2, (i + 1) * STEP); j++) {
          lo = Math.min(lo, from[2 * j]!);
          hi = Math.max(hi, from[2 * j + 1]!);
        }
        to[2 * i] = lo;
        to[2 * i + 1] = hi;
      }
      this.levels.push((from = to));
    }
    this.loudest = Math.max(1, from.reduce((a, b) => Math.max(a, Math.abs(b)), 0));
  }

  get buckets() {
    return this.levels[0]!.length / 2;
  }

  /** More sound at the end. `first` is the number of the first new bucket. */
  with(first: number, more: Int16Array): Peaks {
    const all = new Int16Array(2 * first + more.length);
    all.set(this.levels[0]!.subarray(0, 2 * first));
    all.set(more, 2 * first);
    return new Peaks(all);
  }

  /** The lowest and highest sample between two samples, as parts of full scale. */
  between(first: number, last: number): [number, number] {
    let level = 0, size = BUCKET;
    while (level + 1 < this.levels.length && size * STEP <= last - first) {
      level++;
      size *= STEP;
    }
    const data = this.levels[level]!, a = Math.max(0, Math.floor(first / size)), b = Math.min(data.length / 2, Math.max(a + 1, Math.ceil(last / size)));
    let lo = 0, hi = 0;
    for (let i = a; i < b; i++) {
      lo = Math.min(lo, data[2 * i]!);
      hi = Math.max(hi, data[2 * i + 1]!);
    }
    return [lo / 32767, hi / 32767];
  }
}
