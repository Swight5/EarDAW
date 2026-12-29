/** Reading a WAV file in parts, with Range requests, so that a jump costs one short request and not the whole file. */

export interface WavFormat {
  sampleRate: number;
  channels: number;
  frames: number;
  /** Bytes from the start of the file to the first sample. */
  offset: number;
  bytesPerFrame: number;
  kind: "float32" | "int16" | "int24" | "int32";
}

export function readHeader(data: ArrayBuffer): WavFormat {
  const v = new DataView(data);
  const tag = (at: number) => String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));
  if (v.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("this is not a WAV file");
  let at = 12, code = 0, channels = 0, sampleRate = 0, bytesPerFrame = 0, bits = 0;
  while (at + 8 <= v.byteLength) {
    const name = tag(at), size = v.getUint32(at + 4, true);
    if (name === "fmt ") {
      code = v.getUint16(at + 8, true);
      channels = v.getUint16(at + 10, true);
      sampleRate = v.getUint32(at + 12, true);
      bytesPerFrame = v.getUint16(at + 20, true);
      bits = v.getUint16(at + 22, true);
      if (code === 0xfffe) code = v.getUint16(at + 32, true);
    } else if (name === "data") {
      const kind = code === 3 && bits === 32 ? "float32" : code === 1 && (bits === 16 || bits === 24 || bits === 32) ? (`int${bits}` as const) : null;
      if (!kind || !channels) throw new Error(`cannot play this kind of WAV file (${code}, ${bits} bits)`);
      return { sampleRate, channels, frames: Math.floor(size / bytesPerFrame), offset: at + 8, bytesPerFrame, kind };
    }
    at += 8 + size + (size % 2);
  }
  throw new Error("this WAV file has no sound in it");
}

const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** The samples of each channel, from -1 to 1. */
export function decode(data: ArrayBuffer, f: WavFormat): Float32Array<ArrayBuffer>[] {
  const frames = Math.floor(data.byteLength / f.bytesPerFrame), v = new DataView(data);
  const width = f.bytesPerFrame / f.channels;
  if (f.kind === "float32" && LITTLE) {
    // what StemSight itself writes, many times a second while playing: the numbers are there already and only have to be sorted
    const all = new Float32Array(data, 0, frames * f.channels);
    return Array.from({ length: f.channels }, (_, c) => {
      const out = new Float32Array(frames);
      for (let i = 0, p = c; i < frames; i++, p += f.channels) out[i] = all[p]!;
      return out;
    });
  }
  const read = {
    float32: (p: number) => v.getFloat32(p, true),
    int16: (p: number) => v.getInt16(p, true) / 32768,
    int24: (p: number) => ((v.getInt8(p + 2) << 16) | v.getUint16(p, true)) / 8388608,
    int32: (p: number) => v.getInt32(p, true) / 2147483648,
  }[f.kind];
  return Array.from({ length: f.channels }, (_, c) => {
    const out = new Float32Array(frames);
    for (let i = 0, p = c * width; i < frames; i++, p += f.bytesPerFrame) out[i] = read(p);
    return out;
  });
}

export class WavFile {
  private constructor(readonly url: string, readonly format: WavFormat) {}

  static async open(url: string): Promise<WavFile> {
    return new WavFile(url, readHeader(await part(url, 0, 4096)));
  }

  async read(first: number, last: number): Promise<Float32Array<ArrayBuffer>[]> {
    const f = this.format, end = Math.min(last, f.frames);
    if (first >= end) return Array.from({ length: f.channels }, () => new Float32Array(0));
    return decode(await part(this.url, f.offset + first * f.bytesPerFrame, f.offset + end * f.bytesPerFrame), f);
  }
}

async function part(url: string, first: number, end: number): Promise<ArrayBuffer> {
  const r = await fetch(url, { headers: { range: `bytes=${first}-${end - 1}` } });
  if (r.status !== 206) throw new Error(`the server answered ${r.status} for a part of the sound`);
  return r.arrayBuffer();
}
