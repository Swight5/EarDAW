import { blocks, heardAt, loopEnd, type Loop, type Stretch } from "./plan";
import { Queue } from "./queue";
import { WavFile, type WavFormat } from "./wav";
import meterUrl from "./meter.worklet.ts?worker&url";
import type { Reading } from "./loudness";

const BLOCK_SEC = 1; // how much sound one request brings
const AHEAD_SEC = 0.6; // how far ahead the sound card is fed
const FETCH_SEC = 4; // how far ahead sound is fetched
const FADE_SEC = 0.008; // long enough that nothing clicks, too short to be heard as a fade
const KEEP = 480; // blocks in memory: about a minute of eight tracks

interface Track { name: string; file: WavFile }
interface Run extends Stretch {
  /** Fades in at the start and out at the end. Before it, one lane per track is open or shut. */
  gain: GainNode;
  lanes: GainNode[];
  sources: AudioBufferSourceNode[];
  done: number;
  /** When the loop makes it stop, on the clock of the output. */
  ends: number;
}
export interface Mix { solo: ReadonlySet<string>; mute: ReadonlySet<string> }

export const audible = (track: string, m: Mix) => (m.solo.size ? m.solo.has(track) : !m.mute.has(track));

/** Plays all stems at once, to the sample, so that together they are the recording again. */
export class Player {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private split: ChannelSplitterNode | null = null;
  private meter: AudioWorkletNode | null = null;
  private tracks: Track[] = [];
  private format: WavFormat | null = null;
  private runs: Run[] = [];
  private readonly cache = new Map<string, Promise<AudioBuffer | null>>();
  private readonly ready = new Map<string, AudioBuffer | null>();
  private readonly queue = new Queue(5); // a browser opens six connections, and one stays free for everything else
  private timer = 0;
  private cursor = 0;
  private wanted = 0;
  private loop: Loop | null = null;
  private mix: Mix = { solo: new Set(), mute: new Set() };
  playing = false;
  analysers: { mix: AnalyserNode; left: AnalyserNode; right: AnalyserNode } | null = null;
  onReading: (r: Reading) => void = () => {};
  onState: (playing: boolean) => void = () => {};
  onError: (message: string) => void = () => {};

  get sampleRate() {
    return this.format?.sampleRate ?? 44100;
  }

  /** Another recording. Nothing is fetched but the head of each file. */
  async load(urls: { name: string; url: string }[]) {
    this.stop();
    this.cache.clear();
    this.ready.clear();
    this.cursor = 0;
    this.loop = null;
    const files = await Promise.all(urls.map(async ({ name, url }) => ({ name, file: await WavFile.open(url) })));
    this.format = files[0]?.file.format ?? null;
    if (this.ctx && this.ctx.sampleRate !== this.sampleRate) {
      await this.ctx.close();
      this.ctx = this.master = this.split = this.meter = this.analysers = null;
    }
    this.tracks = files;
  }

  private async start(): Promise<AudioContext> {
    if (!this.ctx) {
      // the rate of the recording: then every sample of the stems falls on a sample of the output
      const ctx = new AudioContext({ sampleRate: this.sampleRate, latencyHint: "interactive" });
      this.ctx = ctx;
      this.master = ctx.createGain();
      this.split = ctx.createChannelSplitter(2);
      const listen = (size: number, smooth: number) => new AnalyserNode(ctx, { fftSize: size, smoothingTimeConstant: smooth, minDecibels: -100, maxDecibels: 0 });
      this.analysers = { mix: listen(4096, 0.75), left: listen(2048, 0), right: listen(2048, 0) };
      this.master.connect(ctx.destination);
      this.master.connect(this.analysers.mix);
      this.master.connect(this.split);
      this.split.connect(this.analysers.left, 0);
      this.split.connect(this.analysers.right, 1);
      await ctx.audioWorklet.addModule(meterUrl);
      this.meter = new AudioWorkletNode(ctx, "loudness", { numberOfOutputs: 0, channelCount: 2, channelCountMode: "explicit" });
      this.meter.port.onmessage = (e: MessageEvent<Reading>) => this.onReading(e.data);
      this.master.connect(this.meter);
    }
    if (this.ctx.state === "suspended") await this.ctx.resume();
    return this.ctx;
  }

  setMix(mix: Mix) {
    this.mix = mix;
    for (const r of this.runs) r.lanes.forEach((lane, i) => lane.gain.setTargetAtTime(audible(this.tracks[i]!.name, mix) ? 1 : 0, this.ctx!.currentTime, FADE_SEC / 2));
  }

  /** Where the playhead is, in seconds. */
  position(): number {
    if (!this.playing || !this.ctx) return this.cursor / this.sampleRate;
    const late = this.ctx.outputLatency || 0; // what is scheduled now is heard a little later
    const at = heardAt(this.runs, (this.ctx.currentTime - late) * this.sampleRate);
    return Math.min(at ?? this.cursor, this.format?.frames ?? 0) / this.sampleRate;
  }

  setLoop(range: [number, number] | null) {
    this.loop = range && { start: Math.round(range[0] * this.sampleRate), end: Math.round(range[1] * this.sampleRate) };
    const now = this.runs[this.runs.length - 1];
    if (now) now.ends = loopEnd(now, this.loop);
  }

  async play(from?: number): Promise<void> {
    if (!this.format) return;
    const ticket = ++this.wanted;
    try {
      const ctx = await this.start();
      let first = from === undefined ? Math.round(this.position() * this.sampleRate) : Math.round(from * this.sampleRate);
      if (first >= this.format.frames - 1) first = this.loop?.start ?? 0;
      await this.fetch(first, first + BLOCK_SEC * this.sampleRate, true);
      if (ticket !== this.wanted) return; // meanwhile something else was asked for
      const at = Math.ceil((ctx.currentTime + 0.02) * ctx.sampleRate);
      this.endRuns(at);
      if (!this.playing) this.meter?.port.postMessage("reset");
      this.begin(at, first);
      this.playing = true;
      this.cursor = first;
      this.pump();
      clearInterval(this.timer);
      this.timer = window.setInterval(() => this.pump(), 40);
      this.onState(true);
    } catch (e) {
      this.stop();
      this.onError(e instanceof Error ? e.message : String(e));
    }
  }

  pause() {
    this.wanted++;
    if (!this.playing || !this.ctx) return;
    this.cursor = Math.round(this.position() * this.sampleRate);
    this.stop();
  }

  seek(sec: number) {
    if (this.playing) return void this.play(sec);
    this.wanted++;
    this.cursor = Math.max(0, Math.round(sec * this.sampleRate));
  }

  private stop() {
    clearInterval(this.timer);
    if (this.ctx) this.endRuns(Math.ceil(this.ctx.currentTime * this.ctx.sampleRate));
    this.runs = [];
    if (this.playing) {
      this.playing = false;
      this.onState(false);
    }
  }

  private begin(at: number, from: number) {
    const ctx = this.ctx!, gain = new GainNode(ctx, { gain: 0 }), when = at / ctx.sampleRate;
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(1, when + FADE_SEC);
    gain.connect(this.master!);
    const lanes = this.tracks.map((t) => {
      const lane = new GainNode(ctx, { gain: audible(t.name, this.mix) ? 1 : 0 });
      lane.connect(gain);
      return lane;
    });
    const run: Run = { at, from, gain, lanes, sources: [], done: 0, ends: 0 };
    run.ends = loopEnd(run, this.loop);
    this.runs.push(run);
  }

  /** Every run fades out from `at` on, while the next one fades in. */
  private endRuns(at: number) {
    const ctx = this.ctx!, when = at / ctx.sampleRate;
    for (const r of this.runs) {
      if (r.ends === -1) continue;
      r.ends = -1;
      const g = r.gain.gain, level = at >= r.at + FADE_SEC * ctx.sampleRate ? 1 : Math.max(0, (at - r.at) / (FADE_SEC * ctx.sampleRate));
      g.cancelScheduledValues(when);
      g.setValueAtTime(level, when);
      g.linearRampToValueAtTime(0, when + FADE_SEC);
      for (const s of r.sources) s.stop(when + FADE_SEC);
    }
  }

  private pump() {
    const ctx = this.ctx, f = this.format;
    if (!ctx || !f || !this.playing) return;
    const rate = ctx.sampleRate, now = ctx.currentTime * rate, horizon = now + AHEAD_SEC * rate, fade = Math.ceil(FADE_SEC * rate);
    for (let r = this.runs[this.runs.length - 1]; r; ) {
      this.feed(r, Math.min(horizon, r.ends === -1 ? 0 : r.ends + fade));
      if (r.ends === -1 || r.ends > horizon) break;
      // the loop: the beginning fades in while what comes after its end fades out
      const at = Math.max(r.ends, Math.ceil(now + 0.005 * rate));
      this.endRuns(at);
      this.begin(at, this.loop!.start);
      r = this.runs[this.runs.length - 1];
    }
    while (this.runs.length > 1 && this.runs[1]!.at < now - rate) this.runs.shift()!.gain.disconnect();
    const at = heardAt(this.runs, now) ?? 0;
    if (at >= f.frames) {
      this.cursor = 0;
      return this.stop();
    }
    const far = at + FETCH_SEC * rate;
    void this.fetch(at, this.loop && at < this.loop.end ? Math.min(far, this.loop.end + fade) : far);
    if (this.loop) void this.fetch(this.loop.start, this.loop.start + rate);
  }

  private feed(run: Run, until: number) {
    const ctx = this.ctx!, rate = ctx.sampleRate, size = BLOCK_SEC * rate;
    for (const b of blocks(run, run.done, until, size, this.format!.frames)) {
      const sounds = this.tracks.map((t) => this.ready.get(`${t.name}/${b.block}`));
      if (sounds.some((s) => s === undefined)) return; // it is on its way, and is tried again in 40 ms
      const late = Math.max(0, Math.ceil(ctx.currentTime * rate) - b.at);
      this.tracks.forEach((_, i) => {
        const buffer = sounds[i];
        if (!buffer || b.skip + late >= buffer.length) return;
        const source = new AudioBufferSourceNode(ctx, { buffer });
        source.connect(run.lanes[i]!);
        source.start((b.at + late) / rate, (b.skip + late) / rate);
        run.sources.push(source);
      });
      run.done = b.block + 1;
    }
  }

  private async fetch(first: number, last: number, urgent = false): Promise<void> {
    const f = this.format!, size = BLOCK_SEC * this.sampleRate, jobs: Promise<unknown>[] = [];
    for (let block = Math.max(0, Math.floor(first / size)); block * size < Math.min(last, f.frames); block++)
      for (const t of this.tracks) jobs.push(this.block(t, block, size, urgent));
    await Promise.all(jobs);
  }

  private block(t: Track, block: number, size: number, urgent: boolean): Promise<AudioBuffer | null> {
    const key = `${t.name}/${block}`, there = this.cache.get(key);
    if (there) {
      if (urgent && !this.ready.has(key)) this.queue.hurry(t.file.url + key);
      return there;
    }
    const job = this.queue.add(t.file.url + key, () => t.file.read(block * size, (block + 1) * size), urgent).then((sides) => {
      const length = sides[0]!.length;
      if (!length) return null;
      const buffer = new AudioBuffer({ length, numberOfChannels: sides.length, sampleRate: t.file.format.sampleRate });
      sides.forEach((s, c) => buffer.copyToChannel(s, c));
      return buffer;
    });
    this.cache.set(key, job);
    job.then((b) => this.cache.get(key) === job && this.ready.set(key, b), () => this.cache.delete(key));
    while (this.cache.size > KEEP) {
      const oldest = this.cache.keys().next().value!;
      this.cache.delete(oldest);
      this.ready.delete(oldest);
    }
    return job;
  }
}
