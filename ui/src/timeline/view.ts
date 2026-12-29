/** Which part of the recording is on the screen. */

export interface View {
  /** The time at the left edge, in seconds. */
  start: number;
  /** Pixels per second. */
  scale: number;
  width: number;
}

export const CLOSEST = 2000; // pixels per second

export const xOf = (v: View, sec: number) => (sec - v.start) * v.scale;
export const secOf = (v: View, x: number) => v.start + x / v.scale;

/** The whole recording, with a little air at its end. */
export const whole = (width: number, duration: number): View => ({ start: 0, scale: width / Math.max(1, duration * 1.01), width });

export function clamp(v: View, duration: number): View {
  const least = whole(v.width, duration).scale;
  const scale = Math.min(CLOSEST, Math.max(least, v.scale));
  const last = Math.max(0, duration * 1.01 - v.width / scale);
  return { width: v.width, scale, start: Math.min(last, Math.max(0, v.start)) };
}

/** Closer by `factor`, with the time under `x` staying where it is. */
export function zoom(v: View, factor: number, x: number, duration: number): View {
  const at = secOf(v, x), scale = clamp({ ...v, scale: v.scale * factor }, duration).scale;
  return clamp({ ...v, scale, start: at - x / scale }, duration);
}

/** Moves only as far as needed to show [start, end], or closer if it would be tiny. */
export function reveal(v: View, start: number, end: number, duration: number): View {
  const shown = v.width / v.scale;
  let scale = v.scale;
  if (end - start > shown * 0.9) scale = v.width / ((end - start) * 1.25);
  const now = v.width / scale;
  if (scale === v.scale && start >= v.start + now * 0.04 && end <= v.start + now * 0.96) return v;
  return clamp({ ...v, scale, start: (start + end) / 2 - now / 2 }, duration);
}

/** Label every nth bar so that the numbers do not touch. */
export function barStep(pixelsPerBar: number, least = 34): number {
  let n = 1;
  while (pixelsPerBar * n < least) n *= 2;
  return n;
}
