import { useState } from "react";
import { api, renderUrl, type Exported, type Exporter } from "../api";
import { KEYS } from "../keys";
import { use } from "../store";
import { setKeys, tell } from "../studio";
import { number, size } from "../words";
import { BUDGETS } from "./AgentView";
import { Dialog } from "./Dialog";
import { Icon } from "./Icon";

function Export({ exporter, project }: { exporter: Exporter; project: string }) {
  const [made, setMade] = useState<Exported | null>(null), [busy, setBusy] = useState(false), [problem, setProblem] = useState(""), [budget, setBudget] = useState(4000);
  const forAgents = exporter.id === "agent_packet";
  const run = () => {
    setBusy(true);
    setProblem("");
    api.export(project, exporter.id, forAgents ? { max_tokens: budget } : {}).then(setMade, (e: Error) => setProblem(e.message)).finally(() => setBusy(false));
  };
  const copy = () => api.packet(project, budget).then((p) => navigator.clipboard.writeText(p.text)).then(() => tell("Copied. Paste it into any chat."), () => tell("The browser did not allow copying.", "problem"));
  return (
    <li data-exporter={exporter.id}>
      <div className="row">
        <div><h3>{exporter.name}</h3><p>{exporter.summary}</p></div>
        {forAgents && (
          <>
            <label className="tokens">Tokens <select value={budget} onChange={(e) => setBudget(Number(e.target.value))}>{BUDGETS.map((b) => <option key={b} value={b}>{number(b)}</option>)}</select></label>
            <button onClick={() => void copy()}><Icon name="copy" />Copy</button>
          </>
        )}
        <button className="primary" disabled={busy} onClick={run}>{busy ? "Writing" : "Export"}</button>
      </div>
      <div role="status">
        {problem && <p className="problem">{problem}</p>}
        {made && (
          <div className="made">
            <a href={renderUrl(project, `${made.folder}.zip`)} download><Icon name="export" />{made.folder}.zip</a>
            <details><summary>{made.files.length} files, {size(made.files.reduce((a, f) => a + f.bytes, 0))}</summary>
              <ul>{made.files.map((f) => <li key={f.name}><a href={renderUrl(project, `${made.folder}/${f.name}`)} download>{f.name}</a> <span>{size(f.bytes)}</span></li>)}</ul>
            </details>
            <p className="path">Also in {made.path}</p>
          </div>
        )}
      </div>
    </li>
  );
}

export function ExportPanel() {
  const exporters = use((s) => s.session?.exporters) ?? [], project = use((s) => s.projectId);
  return <Dialog title="Export" className="export">{project && <ul className="exporters">{exporters.map((e) => <Export key={e.id} exporter={e} project={project} />)}</ul>}</Dialog>;
}

export function HelpPanel() {
  const keys = use((s) => s.keys);
  return (
    <Dialog title="Keys" className="help">
      <dl>{KEYS.map(([k, does]) => <div key={k}><dt><kbd>{k}</kbd></dt><dd>{does}</dd></div>)}</dl>
      <label className="check"><input type="checkbox" checked={keys} onChange={(e) => setKeys(e.target.checked)} />Single keys work anywhere on the page. Turn this off if you control the computer with your voice.</label>
    </Dialog>
  );
}

export function MicrophonePanel() {
  return (
    <Dialog title="The microphone is off" className="microphone">
      <p>StemSight never records before you have allowed it once. Run this in a terminal and answer yes. Then press L again.</p>
      <code>stemsight listen</code>
      <p>Recordings stay on this computer. To try the live view without a microphone, start the studio with a file:</p>
      <code>stemsight ui --simulate song.wav</code>
    </Dialog>
  );
}
