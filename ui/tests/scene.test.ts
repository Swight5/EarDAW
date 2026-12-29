import { describe, expect, test } from "vitest";
import type { Change, SoundEvent } from "../src/api";
import { Events, firstAt } from "../src/scene";

const note = (id: string, start: number, pitch = 60, status = "draft") =>
  ({ id, type: "note", start_sec: start, end_sec: start + 0.5, start_sample: start * 1000, end_sample: start * 1000 + 500, midi_pitch: pitch, status }) as SoundEvent;
const add = (track: string, e: SoundEvent): Change => ({ op: "add", path: `/tracks/${track}/events`, target_id: e.id, before: null, after: { track, ...e } });
const supersede = (track: string, id: string, by: string[]): Change => ({ op: "supersede", path: `/tracks/${track}/events`, target_id: id, before: null, after: { superseded_by: by } });

describe("revisions", () => {
  test("a refined note takes the place of the closest draft", () => {
    const s = new Events();
    s.apply([add("bass", note("a", 1)), add("bass", note("b", 3))]);
    const news = s.apply([add("bass", note("c", 1.02, 64)), supersede("bass", "b", ["c"]), supersede("bass", "a", ["c"])]);
    expect(s.of("bass").map((e) => e.id)).toEqual(["c"]);
    expect(news.moves[0]!.from!.id).toBe("a");
    expect(news.gone).toHaveLength(2);
  });
  test("the order of the changes in a revision does not matter", () => {
    const s = new Events({ bass: [note("a", 1), note("b", 3)] });
    const news = s.apply([supersede("bass", "b", ["c"]), supersede("bass", "a", ["c"]), add("bass", note("c", 1.02))]);
    expect(s.size).toBe(1);
    expect(news.moves[0]!.from).not.toBeNull();
  });
  test("a note does not grow out of something else", () => {
    const s = new Events({ bass: [{ ...note("a", 1), type: "unclassified" } as unknown as SoundEvent] });
    expect(s.apply([add("bass", note("c", 1)), supersede("bass", "a", ["c"])]).moves[0]!.from).toBeNull();
  });
  test("updates and locks change what is there", () => {
    const s = new Events({ bass: [note("a", 1)] });
    const news = s.apply([
      { op: "update", path: "/tracks/bass/events", target_id: "a", before: null, after: { end_sec: 9 } },
      { op: "lock", path: "/", target_id: null, before: null, after: { events: ["a", "unknown"] } },
      { op: "update", path: "/beat_grid", target_id: null, before: null, after: { bpm: 100 } },
    ]);
    expect(s.of("bass")[0]).toMatchObject({ end_sec: 9, status: "locked" });
    expect(news.locked).toBe(1);
  });
  test("hearing a revision twice changes nothing", () => {
    const s = new Events();
    s.apply([add("bass", note("a", 1))]);
    expect(s.apply([add("bass", note("a", 1))]).moves).toEqual([]);
    expect(s.size).toBe(1);
  });
  test("events stay in order", () => {
    const s = new Events({ bass: [note("b", 2), note("a", 1)] });
    s.apply([add("bass", note("c", 1.5))]);
    expect(s.of("bass").map((e) => e.id)).toEqual(["a", "c", "b"]);
    expect(firstAt(s.of("bass"), 1.2)).toBe(1);
    expect(firstAt(s.of("bass"), 9)).toBe(3);
  });
});
