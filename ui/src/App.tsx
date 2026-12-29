import { AgentView } from "./components/AgentView";
import { Icon } from "./components/Icon";
import { ExportPanel, HelpPanel, MicrophonePanel } from "./components/Panels";
import { Ribbon } from "./components/Ribbon";
import { Search } from "./components/Search";
import { Telemetry } from "./components/Telemetry";
import { Timeline } from "./components/Timeline";
import { Transport } from "./components/Transport";
import { useKeys } from "./keys";
import { use } from "./store";
import { dismiss, open } from "./studio";

function Empty() {
  const phase = use((s) => s.phase), problem = use((s) => s.problem), projectId = use((s) => s.projectId);
  if (phase === "failed") return (
    <section className="empty" role="alert">
      <h2>This did not work</h2><p>{problem}</p>
      <button className="primary" onClick={() => (projectId ? void open(projectId) : location.reload())}>Try again</button>
    </section>
  );
  if (phase === "empty") return (
    <section className="empty">
      <h2>No recording yet</h2>
      <p>Press L to record, or make a song to look around in. It appears here by itself.</p>
      <code>stemsight demo</code>
      <p>Your own files work the same way:</p>
      <code>stemsight analyze song.wav</code>
    </section>
  );
  return <section className="empty" aria-busy="true"><p role="status">Opening the project</p></section>;
}

export function App() {
  useKeys();
  const ready = use((s) => s.phase === "ready" && !!s.frame), held = use((s) => s.held), panel = use((s) => s.panel), toasts = use((s) => s.toasts), spoken = use((s) => s.spoken);
  const connected = use((s) => s.connected), started = use((s) => !!s.session);
  return (
    <div className="studio" data-commanding={held} data-ready={ready}>
      <Transport />
      <main>{ready ? <><Timeline /><AgentView /><Ribbon /><Telemetry /></> : <Empty />}</main>
      {started && !connected && <p className="lost" role="status">The connection to StemSight is lost. Trying again. If you ended it, run stemsight ui.</p>}
      <ul className="toasts" role="log" aria-label="Messages">
        {toasts.map((t) => <li key={t.id} data-kind={t.kind}>{t.kind === "problem" && <Icon name="warn" />}{t.text}<button aria-label="Dismiss" onClick={() => dismiss(t.id)}><Icon name="close" /></button></li>)}
      </ul>
      <p className="hidden" role="status">{spoken}</p>
      {panel === "search" && <Search />}
      {panel === "export" && <ExportPanel />}
      {panel === "help" && <HelpPanel />}
      {panel === "microphone" && <MicrophonePanel />}
    </div>
  );
}
