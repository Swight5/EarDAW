/** All movement that is more than a CSS transition. The only file that knows GSAP, whose licence is not an open source one:
 *  whoever wants to do without it replaces these three functions. */

import { gsap } from "gsap";

const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
const snapEase = gsap.parseEase("back.out(1.7)");
const softEase = gsap.parseEase("power3.out");

export interface Snap {
  /** How far event number `order` (0 to 1, by its place on the screen) has got: 0 is the draft, 1 the final place, a little more on the way. */
  at(order: number): number;
  /** The same without overshooting, for what fades. */
  fade(order: number): number;
}

/** Drafts fly to where the second pass found them, from left to right as a wave. */
export function snap(draw: () => void, done: () => void): Snap {
  const wave = { t: 0 }, spread = 0.45;
  const local = (order: number) => Math.min(1, Math.max(0, (wave.t - order * spread) / (1 - spread)));
  if (calm.matches) {
    wave.t = 1;
    queueMicrotask(done);
  } else gsap.to(wave, { t: 1, duration: 0.9, ease: "none", onUpdate: draw, onComplete: done });
  return { at: (o) => snapEase(local(o)), fade: (o) => softEase(local(o)) };
}

/** The view glides to another place. A new glide takes over from the last one. */
export function glide<T extends object>(from: T, to: T, draw: (now: T) => void): void {
  gsap.killTweensOf(from);
  if (calm.matches) return draw(to);
  gsap.to(from, { ...to, duration: 0.35, ease: "power3.out", overwrite: true, onUpdate: () => draw({ ...from }) });
}

/** A panel comes in. */
export function enter(element: HTMLElement): void {
  if (!calm.matches) gsap.from(element, { y: -8, autoAlpha: 0, duration: 0.18, ease: "power2.out", clearProps: "all" });
}
