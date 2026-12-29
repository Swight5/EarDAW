/** All movement that is more than a CSS transition. */

const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

type Curve = (t: number) => number;

/** Fast at first, then slower and slower. A higher power brakes harder. */
export const powerOut = (power: number): Curve => (t) => 1 - (1 - t) ** power;

/** The same, but it goes a tenth past its end and comes back. */
export const backOut: Curve = (t) => 1 + (t - 1) ** 2 * (2.7 * (t - 1) + 1.7);

const soft = powerOut(4);

/** Calls `step` before every picture with the part of the time that has passed, 0 to 1. Returns what stops it. */
function run(ms: number, step: (t: number) => void, done?: () => void): () => void {
  let passed = 0, last = NaN, id = 0;
  const tick = (now: number) => {
    // when the page was busy, the movement waits instead of jumping
    passed = Math.min(ms, passed + Math.min(100, now - last || 0));
    last = now;
    if (passed < ms) id = requestAnimationFrame(tick);
    step(passed / ms);
    if (passed === ms) done?.();
  };
  id = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(id);
}

export interface Snap {
  /** How far event number `order` (0 to 1, by its place on the screen) has got: 0 is the draft, 1 the final place, a little more on the way. */
  at(order: number): number;
  /** The same without overshooting, for what fades. */
  fade(order: number): number;
}

/** Drafts fly to where the second pass found them, from left to right as a wave. */
export function snap(draw: () => void, done: () => void): Snap {
  const spread = 0.45;
  let wave = 0;
  const local = (order: number) => Math.min(1, Math.max(0, (wave - order * spread) / (1 - spread)));
  if (calm.matches) {
    wave = 1;
    queueMicrotask(done);
  } else run(900, (t) => { wave = t; draw(); }, done);
  return { at: (o) => backOut(local(o)), fade: (o) => soft(local(o)) };
}

/** Glides from one set of numbers to another. Returns what stops it, for when something else takes over. */
export function glide<T extends { [K in keyof T]: number }>(from: T, to: T, draw: (now: T) => void): () => void {
  if (calm.matches) {
    draw(to);
    return () => undefined;
  }
  return run(350, (t) => {
    const now = { ...to };
    if (t < 1) for (const k in to) now[k] = (from[k] + (to[k] - from[k]) * soft(t)) as T[typeof k];
    draw(now);
  });
}

/** A panel comes in. */
export function enter(element: HTMLElement): void {
  if (!calm.matches) element.animate([{ opacity: 0, transform: "translateY(-8px)" }, {}], { duration: 180, easing: "cubic-bezier(.215, .61, .355, 1)" });
}
