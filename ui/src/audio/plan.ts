/** When each piece of sound has to start. Kept apart from Web Audio so that it can be tested to the sample. */

/** One uninterrupted stretch of the recording: sample `from` is heard at sample `at` of the output. */
export interface Stretch { at: number; from: number }
export interface Loop { start: number; end: number }

/** Where a stretch reaches the end of the loop, on the clock of the output. Infinity if it is past it already. */
export const loopEnd = (s: Stretch, loop: Loop | null) => (loop && s.from < loop.end ? s.at + loop.end - s.from : Infinity);

/** The sample of the recording that is heard at `now`. `stretches` are in the order of their start. */
export function heardAt(stretches: readonly Stretch[], now: number): number | null {
  for (let i = stretches.length - 1; i >= 0; i--) {
    const s = stretches[i]!;
    if (s.at <= now || i === 0) return s.from + Math.max(0, now - s.at);
  }
  return null;
}

/** The next blocks of `size` samples that a stretch needs until `until` on the clock of the output. */
export function* blocks(s: Stretch, done: number, until: number, size: number, frames: number): Generator<{ block: number; skip: number; at: number }> {
  for (let block = Math.max(done, Math.floor(s.from / size)); ; block++) {
    const first = Math.max(s.from, block * size), at = s.at + first - s.from;
    if (first >= frames || at >= until) return;
    yield { block, skip: first - block * size, at };
  }
}
