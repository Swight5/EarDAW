/** Measures on the audio thread, so that no sample is missed when the page is busy. */

import { Loudness } from "./loudness";

// the page's own type library does not know the names of this thread
declare const sampleRate: number;
declare const registerProcessor: (name: string, kind: unknown) => void;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
}

const NOTHING = new Float32Array(128);

class Meter extends AudioWorkletProcessor {
  private readonly loudness = new Loudness(sampleRate);
  private waited = 0;

  constructor() {
    super();
    this.port.onmessage = () => this.loudness.reset();
  }

  process([input]: Float32Array[][]): boolean {
    const left = input?.[0] ?? NOTHING, right = input?.[1] ?? left;
    this.loudness.push(left, right);
    this.waited += left.length;
    if (this.waited >= sampleRate / 30) {
      this.waited = 0;
      this.port.postMessage(this.loudness.read());
    }
    return true;
  }
}

registerProcessor("loudness", Meter);
