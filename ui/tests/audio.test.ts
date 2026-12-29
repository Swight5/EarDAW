import { describe, expect, test } from "vitest";
import { Loudness, db, kWeighting } from "../src/audio/loudness";
import { blocks, heardAt, loopEnd } from "../src/audio/plan";
import { decode, readHeader } from "../src/audio/wav";

const sine = (rate: number, hz: number, dbfs: number, sec: number, phase = 0) =>
  Float32Array.from({ length: Math.round(rate * sec) }, (_, i) => 10 ** (dbfs / 20) * Math.sin((2 * Math.PI * hz * i) / rate + phase));
const measure = (rate: number, l: Float32Array, r: Float32Array) => {
  const m = new Loudness(rate);
  m.push(l, r);
  return m.read();
};

describe("loudness", () => {
  test("the filters at 48 kHz are those of the standard", () => {
    const [shelf, pass] = kWeighting(48000);
    [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585].forEach((x, i) => expect(shelf[i]).toBeCloseTo(x, 6));
    [1, -2, 1, -1.99004745483398, 0.99007225036621].forEach((x, i) => expect(pass[i]).toBeCloseTo(x, 6));
  });
  // EBU Tech 3341, cases 1 and 2: a 1 kHz tone on both sides is as loud as its peak level says
  test.each([[44100, -23], [48000, -33], [96000, -23]])("a tone at %i Hz with %i dBFS", (rate, level) => {
    const x = sine(rate, 1000, level, 5), m = measure(rate, x, x);
    for (const v of [m.momentary, m.shortTerm, m.integrated]) expect(Math.abs(v - level)).toBeLessThan(0.1);
  });
  test("quiet parts do not count for the whole", () => {
    // EBU Tech 3341, case 3: -36, -23, -36 dBFS gives -23 LUFS
    const m = new Loudness(48000);
    for (const [level, sec] of [[-36, 5], [-23, 20], [-36, 5]] as const) {
      const x = sine(48000, 1000, level, sec);
      m.push(x, x);
    }
    expect(Math.abs(m.read().integrated + 23)).toBeLessThan(0.15);
  });
  test("finds the peak between two samples", () => {
    // a quarter of the sample rate, 45 degrees off: every sample is 3 dB below the real peak
    const x = sine(48000, 12000, -6, 0.5, Math.PI / 4), m = measure(48000, x, x);
    expect(db(Math.max(...x))).toBeCloseTo(-9.01, 1);
    expect(Math.abs(m.highest + 6)).toBeLessThan(0.4);
  });
  test("tells how alike both sides are", () => {
    const x = sine(48000, 440, -12, 0.5);
    expect(measure(48000, x, x).correlation).toBeCloseTo(1);
    expect(measure(48000, x, x.map((v) => -v)).correlation).toBeCloseTo(-1);
    expect(Math.abs(measure(48000, x, sine(48000, 440, -12, 0.5, Math.PI / 2)).correlation)).toBeLessThan(0.01);
  });
  test("silence is no number that could be mistaken for one", () => {
    const m = measure(48000, new Float32Array(48000), new Float32Array(48000));
    expect([m.momentary, m.integrated, m.highest, m.correlation]).toEqual([-Infinity, -Infinity, -Infinity, 0]);
  });
});

function wav(code: number, bits: number, frames: number[][], extra = 0): ArrayBuffer {
  const channels = frames[0]!.length, width = bits / 8, size = frames.length * channels * width;
  const v = new DataView(new ArrayBuffer(12 + 24 + (extra ? 8 + extra : 0) + 8 + size));
  const say = (at: number, s: string) => [...s].forEach((c, i) => v.setUint8(at + i, c.charCodeAt(0)));
  say(0, "RIFF"); say(8, "WAVE"); say(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, code, true); v.setUint16(22, channels, true); v.setUint32(24, 44100, true);
  v.setUint16(32, channels * width, true); v.setUint16(34, bits, true);
  let at = 36;
  if (extra) { say(at, "LIST"); v.setUint32(at + 4, extra, true); at += 8 + extra; }
  say(at, "data"); v.setUint32(at + 4, size, true); at += 8;
  for (const x of frames.flat()) {
    if (code === 3) v.setFloat32(at, x, true);
    else { const n = Math.round(x * 2 ** (bits - 1)); for (let b = 0; b < width; b++) v.setUint8(at + b, (n >> (8 * b)) & 255); }
    at += width;
  }
  return v.buffer;
}

describe("wav", () => {
  const sound = [[0.5, -0.5], [-1, 0.25], [0, 0.75]];
  test.each([[3, 32], [1, 16], [1, 24], [1, 32]])("format %i with %i bits", (code, bits) => {
    const file = wav(code, bits, sound, 10), f = readHeader(file);
    expect(f).toMatchObject({ sampleRate: 44100, channels: 2, frames: 3 });
    const [l, r] = decode(file.slice(f.offset), f);
    expect([...l!]).toEqual([0.5, -1, 0]);
    expect([...r!]).toEqual([-0.5, 0.25, 0.75]);
  });
  test("says what is wrong with other files", () => {
    expect(() => readHeader(new ArrayBuffer(4))).toThrow("not a WAV");
    expect(() => readHeader(wav(6, 8, sound))).toThrow("cannot play");
  });
});

describe("when each piece starts", () => {
  test("pieces follow each other without a gap", () => {
    const got = [...blocks({ at: 5000, from: 250 }, 0, 5700, 100, 10_000)];
    expect(got[0]).toEqual({ block: 2, skip: 50, at: 5000 });
    expect(got[1]).toEqual({ block: 3, skip: 0, at: 5050 });
    expect(got.at(-1)).toEqual({ block: 9, skip: 0, at: 5650 });
  });
  test("nothing after the end of the recording, and nothing twice", () => {
    expect([...blocks({ at: 0, from: 0 }, 2, 1e9, 100, 350)].map((b) => b.block)).toEqual([2, 3]);
  });
  test("a loop ends to the sample, and not at all when it is behind", () => {
    expect(loopEnd({ at: 5000, from: 250 }, { start: 200, end: 1250 })).toBe(6000);
    expect(loopEnd({ at: 5000, from: 2000 }, { start: 200, end: 1250 })).toBe(Infinity);
    expect(loopEnd({ at: 5000, from: 250 }, null)).toBe(Infinity);
  });
  test("knows what is heard, across the seam of a loop", () => {
    const s = [{ at: 1000, from: 500 }, { at: 2000, from: 100 }];
    expect([heardAt(s, 900), heardAt(s, 1999), heardAt(s, 2000), heardAt(s, 2010), heardAt([], 5)]).toEqual([500, 1499, 100, 110, null]);
  });
});
