import { describe, expect, it } from "vitest";
import { Queue } from "../src/audio/queue";

/** Jobs that end only when they are told to. */
function hand() {
  const begun: string[] = [], end = new Map<string, () => void>();
  const job = (name: string) => () => new Promise<string>((ok) => { begun.push(name); end.set(name, () => ok(name)); });
  return { begun, job, end: async (name: string) => { end.get(name)!(); await new Promise((r) => setTimeout(r)); } };
}

describe("queue", () => {
  it("runs only so many at once", async () => {
    const q = new Queue(2), h = hand();
    for (const n of ["a", "b", "c"]) void q.add(n, h.job(n), false);
    expect(h.begun).toEqual(["a", "b"]);
    await h.end("a");
    expect(h.begun).toEqual(["a", "b", "c"]);
  });

  it("a jump goes before everything that waits, in its own order", async () => {
    const q = new Queue(1), h = hand();
    for (const n of ["a", "b", "c"]) void q.add(n, h.job(n), false);
    for (const n of ["x", "y"]) void q.add(n, h.job(n), true);
    for (const n of ["a", "x", "y", "b", "c"]) await h.end(n);
    expect(h.begun).toEqual(["a", "x", "y", "b", "c"]);
  });

  it("what waits already is moved to the front, not done twice", async () => {
    const q = new Queue(1), h = hand();
    for (const n of ["a", "b", "c"]) void q.add(n, h.job(n), false);
    q.hurry("c");
    q.hurry("a");
    for (const n of ["a", "c", "b"]) await h.end(n);
    expect(h.begun).toEqual(["a", "c", "b"]);
  });

  it("goes on after a failure, and the failure arrives", async () => {
    const q = new Queue(1), h = hand();
    const bad = q.add("bad", () => Promise.reject(new Error("gone")), false);
    void q.add("b", h.job("b"), false);
    await expect(bad).rejects.toThrow("gone");
    expect(h.begun).toEqual(["b"]);
  });

  it("gives back the answer of the job", async () => {
    await expect(new Queue(1).add("a", () => Promise.resolve(7), false)).resolves.toBe(7);
  });
});
