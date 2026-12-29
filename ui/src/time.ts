/** Seconds, bars and beats, and how they are written. */

export type Beats = readonly (readonly [sample: number, bar: number, beat: number])[];

/** The index of the last beat that is not after `sample`, or -1. */
export function beatIndex(beats: Beats, sample: number): number {
  let lo = 0, hi = beats.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (beats[mid]![0] <= sample) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

/** "17.3" for the third beat of bar 17. Empty where there is no grid. A time that was rounded just below a beat is on it. */
export function barBeat(beats: Beats, sec: number, sampleRate: number): string {
  const at = beats[Math.max(0, beatIndex(beats, Math.round((sec + 0.001) * sampleRate)))];
  return at ? `${at[1]}.${at[2]}` : "";
}

export interface Bar { bar: number; start: number; end: number }

/** Every bar in seconds. The last one ends with the recording. */
export function bars(beats: Beats, sampleRate: number, duration: number): Bar[] {
  const out: Bar[] = [];
  for (const [sample, bar] of beats) {
    const at = sample / sampleRate, last = out[out.length - 1];
    if (last?.bar === bar) continue;
    if (last) last.end = at;
    out.push({ bar, start: at, end: duration });
  }
  return out;
}

/** "01:04.220" */
export function timecode(sec: number): string {
  const ms = Math.round(Math.max(0, sec) * 1000);
  const two = (n: number) => String(n).padStart(2, "0");
  const hours = Math.floor(ms / 3_600_000);
  return `${hours ? `${two(hours)}:` : ""}${two(Math.floor(ms / 60_000) % 60)}:${two(Math.floor(ms / 1000) % 60)}.${String(ms % 1000).padStart(3, "0")}`;
}

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
export const pitchName = (midi: number) => `${NAMES[midi % 12]}${Math.floor(midi / 12) - 1}`;
