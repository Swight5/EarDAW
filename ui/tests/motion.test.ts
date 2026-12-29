import { beforeEach, describe, expect, it, vi } from "vitest";

/** A browser that shows a picture only when it is told to. */
let pictures = new Map<number, (now: number) => void>(), now = 0, next = 1;
const calm = { matches: false };
vi.stubGlobal("window", { matchMedia: () => calm });
vi.stubGlobal("requestAnimationFrame", (f: (now: number) => void) => (pictures.set(next, f), next++));
vi.stubGlobal("cancelAnimationFrame", (id: number) => pictures.delete(id));
const { backOut, enter, glide, powerOut, snap } = await import("../src/motion");

function pass(ms: number, step = 10) {
  for (const end = now + ms; now < end; ) {
    now += step;
    const due = [...pictures.values()];
    pictures.clear();
    due.forEach((f) => f(now));
  }
}

beforeEach(() => {
  pictures = new Map();
  now = 1000;
  calm.matches = false;
});

describe("curves", () => {
  it("begin at 0 and end at 1", () => {
    for (const f of [backOut, powerOut(3), powerOut(4)]) {
      expect(f(0)).toBeCloseTo(0, 12);
      expect(f(1)).toBeCloseTo(1, 12);
    }
  });

  it("only the first one goes past its end, by a tenth", () => {
    const top = (f: (t: number) => number) => Math.max(...Array.from({ length: 1001 }, (_, i) => f(i / 1000)));
    expect(top(backOut)).toBeCloseTo(1.1, 2);
    expect(top(powerOut(4))).toBe(1);
  });
});

describe("snap", () => {
  it("goes from the draft to the final place, a little past it and back, and ends once", () => {
    const seen: number[] = [], done = vi.fn();
    const s = snap(() => seen.push(s.at(0)), done);
    expect(s.at(0)).toBeCloseTo(0, 12);
    pass(2000);
    expect(Math.max(...seen)).toBeGreaterThan(1.05);
    expect(seen.at(-1)).toBeCloseTo(1, 12);
    expect(done).toHaveBeenCalledTimes(1);
    expect(pictures.size).toBe(0);
  });

  it("is a wave: what is further right starts later, and what fades never overshoots", () => {
    const s = snap(() => { expect(s.fade(0)).toBeLessThanOrEqual(1); }, () => undefined);
    pass(300);
    expect(s.at(0)).toBeGreaterThan(0.5);
    expect(s.at(1)).toBeCloseTo(0, 12);
  });

  it("is still to be seen when the page was busy for a second", () => {
    const s = snap(() => undefined, () => undefined);
    pass(10);
    pass(1000, 1000);
    expect(s.at(1)).toBeLessThan(0.5);
  });

  it("is at its end at once when the system asks for less movement", async () => {
    calm.matches = true;
    const draw = vi.fn(), done = vi.fn(), s = snap(draw, done);
    expect([s.at(0), s.at(1)]).toEqual([1, 1]);
    await Promise.resolve();
    expect(done).toHaveBeenCalledTimes(1);
    expect(pictures.size).toBe(0);
  });
});

describe("glide", () => {
  it("moves every number to its new value and ends there exactly", () => {
    const seen: { start: number; scale: number }[] = [];
    glide({ start: 0, scale: 10 }, { start: 5, scale: 40 }, (v) => seen.push(v));
    pass(1000);
    expect(seen.length).toBeGreaterThan(10);
    expect(seen[10]!.start).toBeGreaterThan(0);
    expect(seen[10]!.start).toBeLessThan(5);
    expect(seen.at(-1)).toEqual({ start: 5, scale: 40 });
  });

  it("can be stopped, and then draws nothing more", () => {
    const draw = vi.fn(), stop = glide({ x: 0 }, { x: 1 }, draw);
    pass(100);
    const before = draw.mock.calls.length;
    stop();
    pass(1000);
    expect(draw).toHaveBeenCalledTimes(before);
  });

  it("is a single step when the system asks for less movement", () => {
    calm.matches = true;
    const draw = vi.fn();
    glide({ x: 0 }, { x: 1 }, draw);
    expect(draw.mock.calls).toEqual([[{ x: 1 }]]);
  });
});

describe("enter", () => {
  it("fades a panel in, unless the system asks for less movement", () => {
    const animate = vi.fn(), panel = { animate } as unknown as HTMLElement;
    enter(panel);
    calm.matches = true;
    enter(panel);
    expect(animate).toHaveBeenCalledTimes(1);
  });
});
