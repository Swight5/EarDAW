interface Job { key: string; urgent: boolean; run: () => void }

/** A few jobs at once, the urgent ones first. A browser's own queue knows no order, and a jump would wait for everything that was fetched ahead. */
export class Queue {
  private readonly waiting: Job[] = [];
  private running = 0;

  constructor(private readonly most: number) {}

  add<T>(key: string, work: () => Promise<T>, urgent: boolean): Promise<T> {
    return new Promise<T>((ok, bad) => {
      this.put({ key, urgent, run: () => void work().then(ok, bad).finally(() => { this.running--; this.next(); }) });
      this.next();
    });
  }

  /** Something that waits is needed at once. */
  hurry(key: string) {
    const at = this.waiting.findIndex((j) => j.key === key && !j.urgent);
    if (at >= 0) this.put({ ...this.waiting.splice(at, 1)[0]!, urgent: true });
  }

  private put(job: Job) {
    const calm = job.urgent ? this.waiting.findIndex((j) => !j.urgent) : -1;
    this.waiting.splice(calm < 0 ? this.waiting.length : calm, 0, job);
  }

  private next() {
    while (this.running < this.most && this.waiting.length) {
      this.running++;
      this.waiting.shift()!.run();
    }
  }
}
