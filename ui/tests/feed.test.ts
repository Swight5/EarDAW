import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Feed } from "../src/api";

/** Connections that answer only when they are told to, like on a bad line. */
class Line {
  static OPEN = 1;
  static all: Line[] = [];
  readyState = 0;
  sent: string[] = [];
  onopen = () => {};
  onclose = () => {};
  constructor(readonly url: string) { Line.all.push(this); }
  send(s: string) { this.sent.push(s); }
  open() { this.readyState = 1; this.onopen(); }
  close() { if (this.readyState !== 3) { this.readyState = 3; this.onclose(); } }
}

describe("the live connection", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("WebSocket", Line);
    vi.stubGlobal("location", { protocol: "https:", host: "studio.example" });
    vi.stubGlobal("window", globalThis);
    Line.all = [];
  });
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

  it("gives up an attempt that nobody answers and tries again", () => {
    const states: boolean[] = [], feed = new Feed(() => {}, (open) => states.push(open));
    feed.watch("song", 3);
    vi.advanceTimersByTime(7900);
    expect(Line.all.length).toBe(1);
    vi.advanceTimersByTime(400);
    expect([Line.all.length, Line.all[0]!.readyState, states]).toEqual([2, 3, [false]]);
    Line.all[1]!.open();
    expect(states).toEqual([false, true]);
    expect(Line.all[1]!.sent.map((s) => JSON.parse(s) as unknown)).toEqual([{ type: "watch", project_id: "song", revision: 3 }]);
    feed.close();
  });

  it("waits longer every time, because a slow line needs it", () => {
    const feed = new Feed(() => {}, () => {});
    vi.advanceTimersByTime(8250 + 15900);
    expect(Line.all.length).toBe(2);
    vi.advanceTimersByTime(700);
    expect(Line.all.length).toBe(3);
    feed.close();
  });

  it("leaves a connection alone that stands", () => {
    const feed = new Feed(() => {}, () => {});
    Line.all[0]!.open();
    vi.advanceTimersByTime(600_000);
    expect([Line.all.length, Line.all[0]!.readyState]).toEqual([1, 1]);
    feed.close();
    vi.advanceTimersByTime(600_000);
    expect(Line.all.length).toBe(1);
  });
});
