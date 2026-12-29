/** One animation loop for the whole page. It rests when nobody has anything to draw. */

type Draw = (now: number) => boolean | void;

const jobs = new Set<Draw>();
const times: number[] = [];
let running = 0;

function tick(now: number) {
  times.push(now);
  while (times.length > 121) times.shift();
  let busy = false;
  for (const job of jobs) busy = job(now) === true || busy;
  running = busy ? requestAnimationFrame(tick) : 0;
  if (!busy) times.length = 0;
}

export function wake() {
  running ||= requestAnimationFrame(tick);
}

/** `job` runs before every picture and says whether it needs another one. */
export function onFrame(job: Draw): () => void {
  jobs.add(job);
  wake();
  return () => jobs.delete(job);
}

/** Pictures per second over the last two seconds, or null while the loop rests. */
export function fps(): number | null {
  return times.length < 20 ? null : ((times.length - 1) * 1000) / (times[times.length - 1]! - times[0]!);
}
