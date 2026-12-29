import { describe, expect, test } from "vitest";
import { barBeat, bars, beatIndex, pitchName, timecode } from "../src/time";
import { CLOSEST, barStep, clamp, reveal, secOf, whole, xOf, zoom } from "../src/timeline/view";

// 120 BPM, 4/4, at 1000 samples a second
const beats = Array.from({ length: 80 }, (_, i) => [i * 500, Math.floor(i / 4) + 1, (i % 4) + 1] as const);

describe("time", () => {
  test("the timecode of the brief", () => {
    expect(`${timecode(64.22)} | Bar ${barBeat(beats, 33.1, 1000)}`).toBe("01:04.220 | Bar 17.3");
    expect(timecode(59.9999)).toBe("01:00.000");
    expect(timecode(3661.5)).toBe("01:01:01.500");
    expect(timecode(-1)).toBe("00:00.000");
  });
  test("a beat begins exactly at its sample", () => {
    expect(beatIndex(beats, 499)).toBe(0);
    expect(beatIndex(beats, 500)).toBe(1);
    expect(beatIndex(beats, -1)).toBe(-1);
    expect(barBeat([], 3, 1000)).toBe("");
    // the server rounds to a tenth of a millisecond, sometimes down
    expect(barBeat([[0, 1, 1], [22051, 2, 1]], 0.498, 44100)).toBe("1.1");
    expect(barBeat([[0, 1, 1], [22051, 2, 1]], 0.4999, 44100)).toBe("2.1");
  });
  test("bars touch each other and end with the recording", () => {
    const all = bars(beats, 1000, 39.5);
    expect(all).toHaveLength(20);
    expect(all[16]).toEqual({ bar: 17, start: 32, end: 34 });
    expect(all[19]!.end).toBe(39.5);
  });
  test("notes have the names musicians use", () => expect([pitchName(60), pitchName(28), pitchName(66)]).toEqual(["C4", "E1", "F#4"]));
});

describe("view", () => {
  const v = whole(1000, 100);
  test("shows everything at first", () => expect(xOf(v, 100)).toBeLessThanOrEqual(1000));
  test("the time under the pointer stays there", () => {
    const at = secOf(v, 300);
    expect(xOf(zoom(v, 4, 300, 100), at)).toBeCloseTo(300, 6);
  });
  test("cannot leave the recording or zoom without end", () => {
    expect(clamp({ ...v, start: -5 }, 100).start).toBe(0);
    expect(clamp({ start: 99, scale: 100, width: 1000 }, 100).start).toBeCloseTo(91);
    expect(zoom(v, 1e9, 0, 100).scale).toBe(CLOSEST);
    expect(zoom(v, 1e-9, 0, 100).scale).toBe(v.scale);
  });
  test("moves only when it has to", () => {
    const close = { start: 10, scale: 100, width: 1000 };
    expect(reveal(close, 12, 13, 100)).toBe(close);
    const there = reveal(close, 50, 51, 100);
    expect(xOf(there, 50.5)).toBeCloseTo(500);
    expect(xOf(reveal(close, 20, 60, 100), 60)).toBeLessThan(1000);
  });
  test("bar numbers do not touch", () => expect([barStep(40), barStep(20), barStep(3)]).toEqual([1, 2, 16]));
});
