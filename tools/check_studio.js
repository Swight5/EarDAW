// The checks that run inside playwright-cli. tools/check_studio.py puts the settings in place of SETTINGS and starts everything.
async page => {
  const { url, part, shots, axe } = SETTINGS;
  const checks = [], numbers = {}, trouble = [];
  const check = (name, ok, detail = "") => checks.push([name, !!ok, String(detail).slice(0, 300)]);
  // the ScriptProcessorNode is this check's own ear, not a part of the studio
  page.on("console", m => ["error", "warning"].includes(m.type()) && !m.text().includes("ScriptProcessorNode is deprecated") && trouble.push(`console ${m.type()}: ${m.text()}`));
  page.on("pageerror", e => trouble.push(`page: ${e.message}`));
  page.on("requestfailed", r => !/ERR_ABORTED/.test(r.failure()?.errorText ?? "") && trouble.push(`request: ${r.url()} ${r.failure()?.errorText}`));
  page.on("websocket", w => w.on("socketerror", e => trouble.push(`websocket: ${e}`)));
  // hear what goes to the loudspeakers. A worklet would be better, but the page rightly loads scripts from its own server only
  await page.addInitScript(() => {
    const connect = AudioNode.prototype.connect;
    window.tap = { on: false, left: [] };
    AudioNode.prototype.connect = function (to, ...more) {
      if (to instanceof AudioDestinationNode && !(this instanceof ScriptProcessorNode)) {
        window.tap.context = this.context;
        const ear = this.context.createScriptProcessor(8192, 2, 2);
        ear.onaudioprocess = e => {
          if (!window.tap.on) return;
          window.tap.left.push(e.inputBuffer.getChannelData(0).slice());
        };
        connect.call(this, ear);
        connect.call(ear, to);
      }
      return connect.call(this, to, ...more);
    };
  });
  // a bad line: nobody answers the first attempt at a live connection, and the second one fails after a while
  if (part === "late") await page.addInitScript(() => {
    const Real = window.WebSocket;
    window.attempts = [];
    window.WebSocket = class extends EventTarget {
      static OPEN = 1;
      constructor(address) {
        super();
        const n = window.attempts.push(Math.round(performance.now()));
        if (n > 2) return new Real(address);
        this.readyState = 0;
        if (n === 2) setTimeout(() => this.close(), 1500);
      }
      close() { if (this.readyState !== 3) { this.readyState = 3; setTimeout(() => this.onclose?.()); } }
    };
  });
  page.setDefaultTimeout(12000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(url);
  const ready = () => page.waitForSelector("[data-ready=true]");
  await ready();
  await page.waitForTimeout(600);
  const time = async () => { const [m, s] = (await page.locator(".clock .time").textContent()).split(":"); return Number(m) * 60 + Number(s); };
  const soloed = async () => (await page.locator(".switches button[aria-label^=Solo][aria-pressed=true]").evaluateAll(b => b.map(x => x.ariaLabel.slice(5)))).sort().join("+");
  const playing = async () => (await page.locator(".play").getAttribute("aria-label")) === "Pause";
  const project = await page.evaluate(async () => (await (await fetch("/api/projects")).json())[0].project_id);
  const scene = await page.evaluate(async p => (await fetch(`/api/projects/${p}/scene`)).json(), project);
  const box = await page.locator(".canvas").boundingBox(), duration = scene.frame.meta.duration_sec;
  const X = sec => box.x + (sec * box.width) / (duration * 1.01), head = 68, row = (box.height - head) / scene.frame.tracks.length;
  const Y = (track, part) => box.y + head + (scene.frame.tracks.findIndex(t => t.name === track) + part) * row;
  const shot = name => page.screenshot({ path: `${shots}/${name}.png` });

  try {
  if (part === "use") {
    const theme = await page.evaluate(async () => {
      const said = (await (await fetch("/api/session")).json()).theme.colors, style = getComputedStyle(document.documentElement);
      return Object.entries(said).filter(([k, v]) => style.getPropertyValue(`--${k.replaceAll("_", "-")}`).trim() !== v).map(([k]) => k);
    });
    check("theme: every token of the plugin is on the page", !theme.length, theme);
    check("theme: the background is the theme's", (await page.evaluate(() => getComputedStyle(document.body).backgroundColor)) === "rgb(11, 13, 18)");
    check("the fault is pinned to its bars", (await page.locator(".findings .where").textContent()) === "Bars 13–20");
    await shot("studio");

    // what is heard is the recording
    const listen = async ms => {
      await page.evaluate(() => { window.tap.left = []; window.tap.on = true; });
      await page.waitForTimeout(ms);
      await page.evaluate(() => { window.tap.on = false; });
    };
    await page.locator(".canvas").click({ position: { x: X(30) - box.x, y: Y("residual", 0.9) - box.y } });
    await page.waitForTimeout(150); // the clock is written with the next picture
    check("a click between sounds moves the playhead", Math.abs((await time()) - 30) < 0.1, await time());
    await page.keyboard.press("Space");
    await page.waitForTimeout(700);
    check("Space plays", await playing());
    await listen(2600);
    const compare = (track, about) => page.evaluate(async ([p, name, sec]) => {
      const join = l => { const o = new Float32Array(l.length * 8192); l.forEach((b, i) => o.set(b, i * 8192)); return o; };
      const got = join(window.tap.left), rate = 44100, first = Math.max(0, Math.round((sec - 6) * rate)), frames = 12 * rate;
      const file = await (await fetch(`/api/projects/${p}/audio/${name}.wav`, { headers: { range: `bytes=${58 + first * 8}-${58 + (first + frames) * 8 - 1}` } })).arrayBuffer();
      const data = new Float32Array(file), src = Float32Array.from({ length: data.length / 2 }, (_, i) => data[2 * i]);
      const from = Math.floor(got.length / 2);
      let best = [1e9, 0];
      for (let o = 0; o < src.length - 512; o++) { let e = 0; for (let k = 0; k < 512 && e < best[0]; k += 4) e += Math.abs(src[o + k] - got[from + k]); if (e < best[0]) best = [e, o]; }
      const shift = best[1] - from; let worst = 0, loud = 0, n = 0;
      for (let i = 0; i < got.length; i++) if (src[i + shift] !== undefined) { worst = Math.max(worst, Math.abs(got[i] - src[i + shift])); loud = Math.max(loud, Math.abs(got[i])); n++; }
      return { worst, loud, sec: n / rate };
    }, [project, track, about]);
    const mix = await compare("original", await time());
    check("the stems played together are the recording, to the sample", mix.worst < 1e-5 && mix.loud > 0.1 && mix.sec > 2, JSON.stringify(mix));
    numbers.playback_error = mix.worst;
    await page.keyboard.press("Space");
    await page.waitForTimeout(100);
    check("Space pauses", !(await playing()));

    // click, jump, loop, solo
    const event = (track, test) => scene.events[track].find(test);
    const chord = event("chords_harmony", e => e.type === "chord" && e.start_sec > 20), snare = event("drums", e => e.drum === "snare" && e.start_sec > 31), boom = event("sfx_foley", e => e.tags[0].label.startsWith("Boom"));
    const odd = event("residual", e => e.type === "unclassified");
    const tries = [
      ["a chord", chord, X((chord.start_sec + chord.end_sec) / 2), Y("chords_harmony", 0.18), "Chords"],
      ["a snare hit", snare, X(snare.start_sec) + 1, Y("drums", 0.08 + (0.84 * 3.5) / 5), "Drums"],
      ["a sound effect", boom, X((boom.start_sec + boom.end_sec) / 2) + 4, Y("sfx_foley", 0.7), "Effects"],
      ["the unexplained sound", odd, X((odd.start_sec + odd.end_sec) / 2), Y("residual", 0.7), "Residual"],
    ];
    const audition = async (name, start, end, solo, act) => {
      await page.keyboard.press("Escape");
      await act();
      await page.waitForTimeout(450);
      const at = await time(), only = await soloed();
      check(`click on ${name}: jumps, loops and is alone`, only === solo && at >= start - 0.05 && at <= Math.max(end, start + 0.25) + 0.05 && (await playing()), `${only || "all"} at ${at}, wanted ${solo || "all"} in ${start.toFixed(2)}–${end.toFixed(2)}`);
    };
    for (const [name, e, x, y, solo] of tries) await audition(name, e.start_sec, e.end_sec, solo, () => page.mouse.click(x, y));
    const [bar] = scene.frame.beats.filter(b => b[1] === 17), after = scene.frame.beats.find(b => b[1] === 18);
    await audition("bar 17", bar[0] / 44100, after[0] / 44100, "", () => page.mouse.click(X(bar[0] / 44100) + 14, box.y + 22 + 12));
    const part2 = scene.frame.timeline_sections[1];
    await audition("the verse", part2.start_sec, part2.end_sec, "", () => page.mouse.click(X(part2.start_sec) + 20, box.y + 10));
    const agent = event("vocals", () => true).words[1];
    await audition("a word", agent.start_sec, agent.end_sec, "Voice", () => page.getByRole("button", { name: "agent", exact: true }).click());
    const fault = scene.critique.findings[0];
    await audition("the masking fault", fault.start_sec, fault.end_sec, "Bass+Drums", () => page.locator(".findings button").click());
    await shot("fault");

    // a loop must not click. This one cuts through held chords, whose own sound is so smooth that even a small click stands out
    await page.keyboard.press("Escape");
    await page.keyboard.press("ControlOrMeta+k");
    await page.locator(".search input").fill("0:22");
    await page.locator(".search li").first().waitFor();
    await page.keyboard.press("Enter");
    await page.getByRole("button", { name: "Solo Chords" }).click();
    await page.waitForTimeout(700);
    await listen(7500);
    const seam = await page.evaluate(async ([p, a, b]) => {
      const rate = 44100, bend = (x, skip) => { let m = 0; for (let i = 2; i < x.length; i++) if (!skip || i % 8192 > 1) m = Math.max(m, Math.abs(x[i] - 2 * x[i - 1] + x[i - 2])); return m; };
      const got = new Float32Array(window.tap.left.length * 8192); window.tap.left.forEach((x, i) => got.set(x, i * 8192));
      const first = Math.round(a * rate), last = Math.round(b * rate);
      const d = new Float32Array(await (await fetch(`/api/projects/${p}/audio/chords_harmony.wav`, { headers: { range: `bytes=${58 + first * 8}-${58 + last * 8 - 1}` } })).arrayBuffer());
      const src = Float32Array.from({ length: d.length / 2 }, (_, i) => d[2 * i]);
      // where two blocks of the ear meet, it now and then loses a moment itself
      return { heard: bend(got, true), recording: bend(src, false), loud: got.reduce((m, x) => Math.max(m, Math.abs(x)), 0), sec: got.length / rate };
    }, [project, 21.9, 26]);
    check("a loop does not click at its seam", seam.loud > 0.02 && seam.sec > 7 && seam.heard <= seam.recording * 1.5, JSON.stringify(seam));
    const [again, now] = [await time(), await soloed()];
    check("a loop in the middle of a sound stays there", again >= 21.9 && again < 26 && now === "Chords", `${now} at ${again}`);
    await page.keyboard.press("Escape");
    check("Escape goes back to the whole song", (await soloed()) === "");

    // keys
    await page.locator(".head .name").nth(1).click();
    await page.keyboard.press("s");
    check("S: solo of the chosen track", (await soloed()) === "Bass", await soloed());
    await page.keyboard.press("s");
    await page.keyboard.press("m");
    check("M: mute", (await page.getByRole("button", { name: "Mute Bass" }).getAttribute("aria-pressed")) === "true");
    await page.keyboard.press("2");
    check("2: the second track is on again", (await page.getByRole("button", { name: "Mute Bass" }).getAttribute("aria-pressed")) === "false");
    await page.locator(".canvas").focus();
    await page.keyboard.press("ArrowUp");
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("ArrowRight");
    const spoken = await page.locator(".studio > p.hidden").textContent();
    check("the arrow keys go from sound to sound and say what it is", /^[A-G]#?\d, Bass, Bar \d+\.\d/.test(spoken), spoken);
    await page.keyboard.press("Enter");
    await page.waitForTimeout(300);
    check("Enter loops it alone", (await soloed()) === "Bass");
    await page.keyboard.press("Escape");
    if (await playing()) await page.keyboard.press("Space");

    // search
    const searches = [
      ["snare hits in bar 12", 2, "Snare", "Drums"], ["where they say hello", 1, "“hello", "Voice"], ["kick bass masking", 1, "Masking", "Bass+Drums"],
      ["unclassified", 1, "", "Residual"], ["chords Em", 6, "Em", "Chords"], ["bar 17", 1, "17", ""], ["purple elephants", 0, "", ""],
    ];
    for (const [text, count, first, solo] of searches) {
      await page.keyboard.press("ControlOrMeta+k");
      await page.locator(".search input").fill(text);
      await page.waitForFunction(() => /match|not/.test(document.querySelector(".understood")?.textContent ?? ""));
      await page.waitForTimeout(250);
      const rows = await page.locator(".search li").allTextContents();
      if (text === "chords Em") { await page.keyboard.press("ArrowDown"); await page.waitForTimeout(400); await shot("search"); }
      const n = Number(/^\d+/.exec(await page.locator(".understood").textContent())?.[0]);
      let went = "";
      if (count) { await page.keyboard.press("Enter"); await page.waitForTimeout(350); went = await soloed(); } else await page.keyboard.press("Escape");
      check(`search “${text}”`, n === count && (!count || (rows[0].toLowerCase().includes(first.toLowerCase()) && went === solo && (await playing()))), `${n} found, first ${rows[0] ?? "–"}, then ${went || "all"}`);
      await page.keyboard.press("Escape");
    }
    if (await playing()) await page.keyboard.press("Space");

    // what the agent sees
    const tokens = async () => Number((await page.locator(".budget strong").textContent()).replaceAll(",", ""));
    const all = await tokens();
    await page.getByLabel("Token budget").selectOption("1000");
    await page.waitForFunction(n => Number(document.querySelector(".budget strong").textContent.replaceAll(",", "")) < n, all);
    check("a smaller budget gives a shorter text", (await tokens()) <= 1000, `${all} then ${await tokens()}`);
    await page.getByRole("radio", { name: "JSON" }).click();
    await page.waitForFunction(() => document.querySelector(".agent pre").textContent.startsWith("{"));
    check("the JSON view is JSON", (await page.evaluate(() => JSON.parse(document.querySelector(".agent pre").textContent).project_id)) === project);
    await shot("json");

    // exports
    await page.getByRole("button", { name: "Export", exact: true }).first().click();
    const wanted = { stems_midi: ["manifest.json", "stems/drums.wav", "midi/drums.mid"], daw_markers: ["tempo-and-markers.mid", "cues.csv"], captions: ["captions.srt", "captions.vtt", "words.srt"], agent_packet: ["context.md", "context.json"] };
    for (const [id, files] of Object.entries(wanted)) {
      const li = page.locator(`[data-exporter=${id}]`);
      await li.getByRole("button", { name: "Export" }).click();
      await li.locator(".made").waitFor({ timeout: 30000 });
      const made = await li.locator(".made li a").allTextContents(), link = await li.locator(".made > a").getAttribute("href");
      const zip = await page.evaluate(async l => { const r = await fetch(l), b = new Uint8Array(await r.arrayBuffer()); return [r.status, b.length, String.fromCharCode(b[0], b[1])]; }, link);
      check(`export ${id}`, files.every(f => made.includes(f)) && zip[0] === 200 && zip[2] === "PK", `${made.length} files, zip of ${zip[1]} bytes`);
    }
    await shot("export");
    await page.keyboard.press("Escape");

    // everybody can use it
    const audit = async name => {
      await page.evaluate(axe);
      const bad = await page.evaluate(async () => (await window.axe.run(document, { runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"] })).violations.map(v => `${v.id}: ${v.nodes.slice(0, 3).map(n => n.target).join(" ")}`));
      check(`accessibility: axe finds nothing (${name})`, !bad.length, bad.join("; "));
    };
    await audit("tracks");
    await page.keyboard.press("ControlOrMeta+k");
    await page.locator(".search input").fill("bass");
    await page.waitForTimeout(400);
    await audit("search");
    await page.keyboard.press("Escape");
    await page.keyboard.press("?");
    await page.waitForTimeout(300);
    await audit("keys");
    await page.keyboard.press("Escape");
    for (const width of [1440, 1024, 768, 390]) {
      await page.setViewportSize({ width, height: 900 });
      await page.waitForTimeout(350);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      check(`fits a window of ${width}`, over <= 0, `${over} px too wide`);
      if (width < 1440) await shot(`width-${width}`);
    }
  }

  if (part === "late") {
    check("the project is shown without the live connection", (await page.evaluate(() => window.attempts.length)) === 1 && (await page.locator(".findings .where").count()) === 1);
    check("and nothing claims that a connection was lost", (await page.locator(".lost").count()) === 0);
    await page.waitForSelector(".lost");
    const said = await page.locator(".lost").textContent(), note = await page.locator(".lost").boundingBox(), play = await page.locator(".play").boundingBox();
    check("after a while the page says what is missing", said.startsWith("Live updates do not get through yet."), said);
    check("the note does not cover the controls", note.y > play.y + play.height, `${note.y} ${play.y}`);
    await shot("late");
    await page.waitForFunction(() => !document.querySelector(".lost"));
    check("a later attempt succeeds, and the note goes away", (await page.evaluate(() => window.attempts.length)) === 3, await page.evaluate(() => window.attempts.join(" ")));
  }

  if (part === "live") {
    // a revision made by hand first: a draft has to travel to where the second pass found it
    await page.unrouteAll();
    const revisions = [];
    page.on("websocket", w => w.on("framereceived", f => { const m = JSON.parse(f.payload); if (m.type === "revision") revisions.push(m); }));
    await page.reload();
    await ready();
    await page.keyboard.press("l");
    await page.locator(".record[aria-pressed=true]").waitFor({ timeout: 20000 });
    await page.locator(".ribbon li[data-status=draft]").first().waitFor({ timeout: 30000 });
    check("live: words appear as first guesses", true, await page.locator(".ribbon li[data-status=draft]").first().textContent());
    await shot("live-drafts");
    await page.keyboard.down("d");
    await page.waitForTimeout(300);
    check("live: holding D shows command mode", await page.locator(".commanding").isVisible());
    await shot("command-mode");
    await page.keyboard.up("d");
    await page.waitForTimeout(200);
    check("live: letting go ends it", !(await page.locator(".commanding").count()));
    await page.locator(".ribbon li[data-status=locked]").first().waitFor({ timeout: 45000 });
    check("live: the second pass locks its words", true, await page.locator(".ribbon li[data-status=locked]").first().textContent());
    // record the pictures from now to the next revision that replaces drafts
    const ops = () => revisions.flatMap(r => r.changes).reduce((n, c) => ({ ...n, [c.op]: (n[c.op] ?? 0) + 1 }), {});
    check("live: drafts were superseded", (ops().supersede ?? 0) > 0 && (ops().lock ?? 0) > 0, JSON.stringify(ops()));
    await shot("live-locked");
    await page.keyboard.press("l");
    await page.locator(".pass[data-status=locked]").waitFor({ timeout: 60000 });
    await page.waitForTimeout(1200);
    check("live: the finished recording can be played", await page.locator(".play").isEnabled());
    const books = await page.locator(".books").textContent();
    check("live: its tracks add up", /The tracks add up/.test(books), books);
    await shot("live-finished");
  }

  if (part === "snap") {
    // the page gets a made-up revision through a real WebSocket, and its pictures are measured
    await page.routeWebSocket(/\/api\/live/, ws => {
      const server = ws.connectToServer();
      server.onMessage(m => ws.send(m));
      ws.onMessage(m => server.send(m));
      page.pushRevision = r => ws.send(JSON.stringify(r));
    });
    await page.reload();
    await ready();
    await page.waitForTimeout(700);
    const note = (id, start, pitch, status, pass) => ({ id, type: "note", start_sec: start, end_sec: start + 2, start_sample: Math.round(start * 44100), end_sample: Math.round((start + 2) * 44100), confidence: 0.9, status, source_pass: pass, midi_pitch: pitch, velocity: 100 });
    const add = e => ({ op: "add", path: "/tracks/melody_lead/events", target_id: e.id, before: null, after: { track: "melody_lead", ...e } });
    page.pushRevision({ type: "revision", revision_id: 2, refinement_status: "refining", changes: [add(note("ev_a", 3, 74, "draft", "A"))] });
    await page.waitForTimeout(1300);
    // the left edge of the note, picture by picture
    await page.evaluate(([left, top, width, height]) => {
      const canvas = document.querySelector(".canvas canvas"), ratio = canvas.width / canvas.clientWidth, seen = (window.seen = []), begun = performance.now();
      // a copy is read, so that the page's own canvas stays as fast as it is
      const copy = Object.assign(document.createElement("canvas"), { width: canvas.width, height: canvas.height }), c = copy.getContext("2d", { willReadFrequently: true });
      const look = () => {
        c.clearRect(0, 0, copy.width, copy.height);
        c.drawImage(canvas, 0, 0);
        const d = c.getImageData(left * ratio, top * ratio, width * ratio, height * ratio), w = d.width;
        let x = -1;
        for (let i = 0; i < w && x < 0; i++) for (let y = 0; y < d.height; y++) { const p = 4 * (y * w + i); if (d.data[p + 2] > 120 && d.data[p + 2] > d.data[p] + 60) { x = i; break; } }
        seen.push([Math.round(performance.now() - begun), x < 0 ? null : x / ratio]);
        if (performance.now() - begun < 1800) requestAnimationFrame(look);
      };
      requestAnimationFrame(look);
    }, [20, head + 3 * row + 4, 330, row - 10]);
    page.pushRevision({ type: "revision", revision_id: 3, refinement_status: "refining", changes: [
      { op: "supersede", path: "/tracks/melody_lead/events", target_id: "ev_a", before: null, after: { superseded_by: ["ev_b"] } }, add(note("ev_b", 12, 74, "locked", "B")),
    ] });
    await page.waitForTimeout(2000);
    const seen = (await page.evaluate(() => window.seen)).filter(s => s[1] !== null), from = seen[0][1], to = seen[seen.length - 1][1], want = X(12) - box.x - 20;
    const between = new Set(seen.filter(s => s[1] > from + 3 && s[1] < to - 3).map(s => s[1])).size, over = Math.max(...seen.map(s => s[1])) - to;
    check("a draft travels to its final place", Math.abs(to - want) < 3 && between >= 6, `from ${from.toFixed(0)} to ${to.toFixed(0)} px (wanted ${want.toFixed(0)}), ${between} places between, ${over.toFixed(1)} px past it and back`);
    // and at once for whoever does not want movement
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.reload();
    await ready();
    await page.waitForTimeout(500);
    check("no movement when the system asks for less", await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches && getComputedStyle(document.querySelector("button")).transitionDuration === "1e-05s"));
    await page.emulateMedia({ reducedMotion: "no-preference" });
    // a theme from another plugin changes the page without a new build
    await page.route("**/api/session", async r => { const a = await r.fetch(), j = await a.json(); j.theme.colors.drums = "#12ab34"; j.theme.colors.background = "#101010"; await r.fulfill({ response: a, json: j }); });
    await page.reload();
    await ready();
    check("another theme is used at once", (await page.evaluate(() => [getComputedStyle(document.body).backgroundColor, getComputedStyle(document.querySelector(".head .swatch")).backgroundColor].join())) === "rgb(16, 16, 16),rgb(18, 171, 52)");
    // the server goes away and comes back
  }

  if (part === "speed") {
    // from the click to the new place being heard, while the longest loop is still being loaded
    const waits = [], device = [];
    for (let i = 0; i < 12; i++) {
      await page.reload();
      await ready();
      await page.waitForTimeout(250);
      await page.mouse.click(X(scene.frame.timeline_sections[1].start_sec) + 20, box.y + 10);
      await page.waitForTimeout(350);
      const bar = [15, 16, 18, 19, 20, 22][i % 6], at = scene.frame.beats.find(b => b[1] === bar)[0] / 44100;
      await page.evaluate(from => { window.waited = null; addEventListener("pointerdown", () => { const begun = performance.now(), look = () => {
        const [m, s] = document.querySelector(".clock .time").textContent.split(":"), now = Number(m) * 60 + Number(s);
        if (now >= from - 0.02 && now < from + 3) window.waited = performance.now() - begun; else requestAnimationFrame(look); }; look(); }, { capture: true, once: true }); }, at);
      await page.mouse.click(X(at) + 14, box.y + 22 + 12);
      await page.waitForFunction(() => window.waited !== null);
      const late = await page.evaluate(() => 1000 * window.tap.context.outputLatency);
      waits.push((await page.evaluate(() => window.waited)) - late);
      device.push(late);
    }
    waits.sort((a, b) => a - b);
    numbers.jump_ms = { median: Math.round(waits[6]), worst: Math.round(waits[11]), "and the sound device adds": Math.round(Math.max(...device)) };
    check("a jump takes less than 0.15 s, and 0.25 s at worst, even while a long loop loads", waits[6] < 150 && waits[11] < 250, JSON.stringify(numbers.jump_ms));
    numbers.gpu = await page.evaluate(() => { const g = document.createElement("canvas").getContext("webgl"), i = g?.getExtension("WEBGL_debug_renderer_info"); return i ? g.getParameter(i.UNMASKED_RENDERER_WEBGL) : "none"; });
    const measure = async (name, ms, during) => {
      await page.evaluate(ms => { window.gaps = []; let last = 0; const end = performance.now() + ms; const f = t => { if (last) window.gaps.push(t - last); last = t; if (t < end) requestAnimationFrame(f); }; requestAnimationFrame(f); }, ms);
      if (during) await during();
      else await page.waitForTimeout(ms + 100);
      await page.waitForTimeout(200);
      const g = (await page.evaluate(() => window.gaps)).sort((a, b) => a - b), sum = g.reduce((a, b) => a + b, 0);
      numbers[name] = { fps: +((g.length * 1000) / sum).toFixed(2), p95_ms: +g[Math.floor(g.length * 0.95)].toFixed(1), worst_ms: +g[g.length - 1].toFixed(1), late: g.filter(x => x > 25).length, pictures: g.length };
      return numbers[name];
    };
    await page.keyboard.press("Space");
    await page.waitForTimeout(1500);
    const calm = await measure("playing", 12000);
    check("playing with all meters: 60 pictures a second", calm.fps >= 58, JSON.stringify(calm));
    const busy = await measure("playing and zooming", 6000, async () => {
      await page.mouse.move(box.x + 400, box.y + 300);
      await page.keyboard.down("Control");
      for (let i = 0; i < 90; i++) { await page.mouse.wheel(0, i < 45 ? -14 : 14); await page.waitForTimeout(60); }
      await page.keyboard.up("Control");
    });
    check("playing and zooming at once: at least 55", busy.fps >= 55, JSON.stringify(busy));
    check("the page's own counter agrees", Math.abs(Number(await page.locator(".rate").getAttribute("data-fps")) - 60) < 4, await page.locator(".rate").getAttribute("data-fps"));
  }

  } catch (e) {
    check(`${part} runs to its end`, false, `after “${checks[checks.length - 1]?.[0]}”: ${e.message}`);
    await shot(`stopped-${part}`);
  }
  check(`no error on the page, its console or its connections (${part})`, !trouble.length, trouble.join(" | "));
  return { checks, numbers };
}
