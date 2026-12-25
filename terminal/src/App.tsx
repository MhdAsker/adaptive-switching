import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity, ArrowLeft, ArrowRight, BarChart3, BatteryCharging, CalendarDays, ChevronDown, CircleDot,
  Clock3, Database, Download, FastForward, FlaskConical, GitBranch, Layers3, LayoutDashboard, Pause, Play,
  Radio, RotateCcw, SkipForward, X, Zap,
} from "lucide-react";
import { MarketChart, RaceChart, ResearchChart } from "./charts";
import { Arena, Audit, BatteryTwin, EventFeed, Fundamentals, Intelligence, Opportunity, RaceTable,
  regimeLabel } from "./panels";
import { useReplay } from "./replay";
import ResearchLab from "./lab";
import { clock, day, expertColor, expertName, fmt, money, number, percent, text } from "./types";
import type { Case, Data, ReplayEvent, Run, State, Table } from "./types";

type View = "Command center" | "Strategy race" | "Case studies" | "Research" | "Research Lab";
const navigation = [
  { name: "Command center", icon: LayoutDashboard },
  { name: "Strategy race", icon: BarChart3 },
  { name: "Case studies", icon: GitBranch },
  { name: "Research", icon: Database },
  { name: "Research Lab", icon: FlaskConical },
] as const;
const demoRun: Run = { id: "demo", mode: "DEMONSTRATION", available: true, batteries: ["1h", "2h", "4h"],
  policies: ["B12", "B13", "B14", "B15"] };
const fallbackPolicies: Record<string, string> = { B12: "Combined hard", B13: "Combined soft",
  B14: "Drift-aware hard", B15: "Drift-aware soft" };
const speeds = [1, 10, 60, 300, 1000];
const utcInput = (at: number) => at ? new Date(at).toISOString().slice(0, 16) : "";

function ReplayRange({ start, end, onApply, onReset, custom }: {
  start: number; end: number; onApply: (a: number, b: number) => boolean;
  onReset: () => void; custom: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState(false);
  return <div className="range-control">
    <button className="small" type="button" disabled={!start || !end} aria-expanded={open}
      onClick={() => {setOpen(!open); setError(false);}}>{custom ? "Edit range" : "Set range"}</button>
    {open && <form className="range-popover" onSubmit={event => {
      event.preventDefault();
      const inputs = new FormData(event.currentTarget);
      if (onApply(Date.parse(inputs.get("start") + "Z"), Date.parse(inputs.get("end") + "Z"))) {
        setOpen(false);
      } else setError(true);
    }}>
      <label><span>START · UTC</span><input aria-label="Range start UTC" name="start" type="datetime-local"
        required defaultValue={utcInput(start)} /></label>
      <label><span>END · UTC</span><input aria-label="Range end UTC" name="end" type="datetime-local"
        required defaultValue={utcInput(Math.ceil(end / 60000) * 60000)} /></label>
      {error && <p role="alert">Choose an increasing interval within the run.</p>}
      <div><button type="button" className="small" onClick={() => {onReset();setOpen(false);}}>Reset range</button>
        <button type="submit" className="small active">Apply range</button></div>
    </form>}
  </div>;
}

function useJson<T>(url: string, initial: T) {
  const [value, setValue] = useState(initial);
  const [error, setError] = useState("");
  useEffect(() => {
    const abort = new AbortController();
    setValue(initial);
    setError("");
    if (url) fetch(url, { signal: abort.signal }).then(r => {
      if (!r.ok) throw new Error("The requested artifact is unavailable.");
      return r.json();
    }).then(data => { if (!abort.signal.aborted) setValue(data); }).catch(e => {
      if (!abort.signal.aborted) setError(e.message);
    });
    return () => abort.abort();
    // Initial value is only used when the endpoint changes.
  }, [url]);
  return { value, error };
}

function StatBar({ state }: { state: State }) {
  const d = state.last.decision?.data ?? {};
  const b = state.last.battery?.data ?? {};
  const asset = state.meta?.config?.battery ?? {};
  const capacity = state.meta?.capacity ?? null;
  const soc = capacity && state.meta?.active_trading
    ? (number(b.energy_end) !== null ? Number(b.energy_end) / capacity : number(asset.initial_soc))
    : null;
  const fit = state.last["pnl:" + state.meta?.active_trading]?.data;
  const info = [
    { name:"Adaptive forecast", value:fmt(d.prediction), unit:"EUR/MWh", icon:Activity, tone:"#b3a5ff", sub:"Issued point forecast" },
    { name:"Observed " + (state.meta?.target_name ?? "ID1"), value:fmt(state.last.outcome?.data.price), unit:"EUR/MWh", icon:Radio, tone:"#48dcca", sub:"Latest released target" },
    { name:"Dominant regime", value:regimeLabel(d.regime), unit:"", icon:Layers3, tone:expertColor(d.regime), sub:"Fundamental relevance" },
    { name:"Active expert", value:expertName(d.driver), unit:"", icon:GitBranch, tone:expertColor(d.driver), sub:state.meta?.policy.endsWith("3") || state.meta?.policy.endsWith("5") ? "Largest mixture weight" : "Hard selection" },
    { name:"Battery SOC", value:percent(soc), unit:"", icon:BatteryCharging, tone:"#59b9ff", sub:"Last delivered state" },
    { name:"Simulated P&L", value:money(fit?.total), unit:"", icon:BarChart3, tone:Number(fit?.total ?? 0) < 0 ? "#f37085" : "#47dba6", sub:"Inventory-adjusted" },
  ];
  return <div className="stats-bar">{info.map(({name,value,unit,icon:Icon,tone,sub}) => <div key={name}
    className="stat" style={{ "--accent": tone } as React.CSSProperties}><span className="stat-name"><Icon size={15} />{name}</span>
    <div><b className={name === "Active expert" || name === "Dominant regime" ? "stat-text" : ""}>{value}</b>{unit && <span className="stat-unit">{unit}</span>}</div>
    <span className="stat-sub">{sub}</span></div>)}</div>;
}

function Playback({ replay, start, end }: { replay: ReturnType<typeof useReplay>; start: number; end: number }) {
  const { state, playing, speed, setSpeed, seek, jump, notice, status } = replay;
  const at = state.at || start;
  const range = Math.max(end - start, 1);
  const value = Math.max(0, Math.min(1, (at - start) / range));
  const ready = Boolean(state.meta) && status === "Connected";
  const [scrub, setScrub] = useState<number | null>(null);
  const pendingScrub = useRef<number | null>(null);
  const scrubTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (scrubTimer.current) clearTimeout(scrubTimer.current); }, []);
  function scrubAt(target: number) {
    replay.setPlaying(false);
    setScrub(target);
    pendingScrub.current = target;
    if (scrubTimer.current) clearTimeout(scrubTimer.current);
    scrubTimer.current = setTimeout(() => {
      if (pendingScrub.current !== null) seek(pendingScrub.current);
      setScrub(null);
    }, 75);
  }
  const activeClock = scrub ?? at;
  return <section className="playback" aria-label="Replay controls">
    <div className="play-controls">
      <button className="icon-btn" disabled={!ready} onClick={() => seek(start)} aria-label="Restart replay" title="Restart replay"><RotateCcw size={16} /></button>
      <button className="play-button" disabled={!ready} aria-label={playing ? "Pause replay" : "Play replay"}
        onClick={() => !playing && at >= end ? seek(start, true) : replay.setPlaying(!playing)}>{playing ? <Pause size={18} fill="currentColor" /> : <Play size={18} fill="currentColor" />}</button>
      <button className="icon-btn" disabled={!ready} onClick={() => jump("decision")} aria-label="Step forward" title="Step one forecast"><SkipForward size={17} /></button>
    </div>
    <div className="play-timeline">
      <div className="play-clock"><span>{ready ? day(activeClock) : "Replay clock"} <b>{clock(activeClock)}</b></span>
        <span className="play-feedback" role="status">{notice || (ready ? (playing ? "Playing" : "Paused") : status)}</span>
        <span className="clock-progress">{fmt(value * 100,0)}%</span></div>
      <input aria-label="Replay timeline" type="range" min={start || 0} max={Math.max(start + 1, end)}
        step={1} value={activeClock || 0} disabled={!ready} onChange={event => scrubAt(Number(event.target.value))}
        style={{ "--position": value * 100 + "%" } as React.CSSProperties} />
    </div>
    <div className="step-menu"><button className="small" disabled={!ready} onClick={() => jump("switch")}><GitBranch size={13} /> Switch</button>
      <button className="small" disabled={!ready} onClick={() => jump("drift")}><Activity size={13} /> Drift</button>
      <button className="small" disabled={!ready} onClick={() => jump("trade")}><Zap size={13} /> Trade</button></div>
    <label className="speed regime-jump"><select aria-label="Jump to next regime" value="" disabled={!ready}
      onChange={event => jump("regime:" + event.target.value)}>
      <option value="" disabled>Regime</option>
      {["wind","solar","scarcity","momentum","interaction"].map(regime =>
        <option key={regime} value={regime}>{regimeLabel(regime)}</option>)}
    </select></label>
    {state.meta?.target_name === "ID-AEP" && <label className="speed regime-jump">
      <select aria-label="Jump to next market event" value="" disabled={!ready} onChange={event=>jump(event.target.value)}>
        <option value="" disabled>Market event</option>
        <option value="spike">Price spike</option><option value="negative">Negative price</option>
        <option value="major_error">Major forecast error</option>
      </select>
    </label>}
    <label className="speed"><FastForward size={14} /><select aria-label="Playback speed" value={speed}
      onChange={e => setSpeed(Number(e.target.value))}>{speeds.map(x => <option key={x} value={x}>{x.toLocaleString("en-GB")}×</option>)}</select></label>
  </section>;
}

function Cases({ run, policy, battery, open }: { run:string; policy:string; battery:string; open: (c:Case) => void }) {
  const { value, error } = useJson<{cases: Case[]}>("/api/cases?" + new URLSearchParams({ run, policy, battery }), {cases: []});
  return <div className="case-workspace"><h2>Replay case studies</h2>
    <p>Retrospective selection from the entire run. Opening a case rewinds replay to before the event.</p>
    {error && <p role="status">{error}</p>}
    <div className="case-grid">{value.cases.map(item => <button className="panel case-card" key={item.kind + item.at}
      onClick={() => open(item)}><div className="case-top"><GitBranch size={18} /><span>{day(item.at)} · {clock(item.at)}</span></div>
      <h3>{item.title}</h3><p>{item.description}</p><span className="case-open">Replay case <ArrowRight size={14} /></span></button>)}</div>
  </div>;
}

function Research({ run, battery }: { run: string; battery: string }) {
  const query = new URLSearchParams({ run, battery });
  const { value: catalog, error } = useJson<{ mode?:string; provenance?:string; tables:Table[]; configuration?:Data; receipts?:Data }>(
    "/api/research?" + query, { tables: [] });
  const [table, setTable] = useState("evaluation");
  const { value, error: detailError } = useJson<{ name?: string; rows: Data[]; total?: number }>(
    catalog.tables.find(t => t.id === table)?.rows ? "/api/research/" + table + "?" + query : "", { rows: [] });
  const first = value.rows[0];
  const columns = first ? Object.keys(first) : [];
  return <section className="panel research-workspace"><h2>Scientific workspace</h2>
    <p>{catalog.mode ? catalog.mode + " · " : ""}{catalog.provenance || "Loading run metadata"}</p>
    {error && <p role="status">{error}</p>}
    <div className="research-layout">
      <div className="research-nav">{catalog.tables.map(row => <button key={row.id}
        className={table === row.id ? "active" : ""} onClick={() => setTable(row.id)}>
        {row.name}<span>{row.rows || "—"}</span></button>)}</div>
      <div className="research-table">
        <div className="research-heading"><h3>{catalog.tables.find(row => row.id === table)?.name ?? "Research table"}</h3>
          {!!columns.length && <a className="small" href={"/api/research/" + table + "?" + query + "&download=true"}><Download size={14} /> Export CSV</a>}</div>
        {!columns.length && <p>{detailError || "This run has no saved results for this table."}</p>}
        {!!columns.length && <><ResearchChart table={table} rows={value.rows} mode={catalog.mode ?? ""} />
          <p>{value.total} rows · showing up to 80</p><div className="table-scroll">
          <table><thead><tr>{columns.map(c => <th key={c}>{c.replaceAll("_", " ")}</th>)}</tr></thead>
            <tbody>{value.rows.map((row, i) => <tr key={i}>{columns.map(c => <td key={c}>
              {typeof row[c] === "number" ? fmt(row[c], 3) : typeof row[c] === "object" && row[c] !== null ?
                JSON.stringify(row[c]) : String(row[c] ?? "—")}</td>)}</tr>)}</tbody></table>
        </div></>}
        <details><summary>Experiment configuration and provenance</summary>
          <pre>{JSON.stringify({configuration:catalog.configuration, receipts:catalog.receipts}, null, 2)}</pre></details>
      </div>
    </div>
  </section>;
}

export default function App() {
  const [view, setView] = useState<View>("Command center");
  const [run, setRun] = useState("demo");
  const [policy, setPolicy] = useState("B12");
  const [battery, setBattery] = useState("2h");
  const [detail, setDetail] = useState<ReplayEvent | null>(null);
  const [from, setFrom] = useState<number | null>(null);
  const [to, setTo] = useState<number | null>(null);
  const runs = useJson<{runs: Run[]; policies:Record<string,string>; default_run?: string}>("/api/runs", { runs: [demoRun], policies:fallbackPolicies });
  const replay = useReplay(run, policy, battery, to);
  const { state } = replay;
  const selectedRun = runs.value.runs.find(x => x.id === run) ?? demoRun;
  const start = from ?? state.meta?.start ?? 0, end = to ?? state.meta?.end ?? 0;
  const modal = useRef<HTMLDialogElement>(null);
  const started = useRef(false);
  useEffect(() => {
    if (detail && !modal.current?.open) modal.current?.showModal();
    if (!detail && modal.current?.open) modal.current?.close();
  }, [detail]);
  const setDataset = (value:string) => {
    const entry = runs.value.runs.find(x => x.id === value);
    if (!entry?.available) return;
    setRun(value); setBattery(value === "demo" ? "2h" : "recorded");
    setPolicy(entry.policies.includes(policy) ? policy : entry.policies[0]);
    setFrom(null); setTo(null);
  };
  useEffect(() => {
    if (started.current || !runs.value.default_run) return;
    started.current = true;
    if (runs.value.default_run === "historical") setDataset("historical");
  }, [runs.value]);
  const changeRange = (a: number, b: number) => {
    if (!Number.isFinite(a) || !Number.isFinite(b) || !state.meta) return false;
    const l = Math.max(a, state.meta.start), r = Math.min(b, state.meta.end);
    if (r <= l) return false;
    setFrom(l); setTo(r); replay.seek(l);
    return true;
  };
  const changeDate = (date: string) => {
    const utc = Date.parse(date + "T00:00:00Z");
    changeRange(utc, utc + 86400000);
  };
  const dateValue = state.at ? new Date(state.at).toISOString().slice(0, 10) : "";
  const lab = view === "Research Lab";
  return <div className="app-shell">
    <header className="masthead">
      <div className="brand"><div className="brand-mark"><Zap size={21} fill="currentColor" /></div>
        <div><b>Gridpulse<span>.</span></b><small>ENERGY INTELLIGENCE</small></div></div>
      <div className="mast-divider" /><div className="market-mark"><span className="flag-de" />
        <b>{state.meta?.target_name === "ID-AEP" ? "DE" : "DE–LU"}</b><span>German intraday</span></div>
      {!lab && <div className="mast-right"><span className={"feed-status " + (replay.status === "Connected" ? "" : "waiting")}>
        <i />{replay.status === "Connected" ? "Replay connected" : replay.status}</span>
        <div className="mast-divider" /><span className={"mode-badge " + (run === "demo" ? "demo" : "history")}><CircleDot size={13} />{selectedRun.mode}</span></div>}
    </header>
    <aside className="rail" aria-label="Terminal navigation">
      <div>{navigation.map(({name,icon:Icon}) => <button key={name} onClick={() => setView(name)}
        aria-current={view === name ? "page" : undefined} aria-label={name} title={name}><Icon size={20} /></button>)}</div>
      <div className="rail-end"><div title="Local replay engine"><Radio size={17} /></div><span>DE</span></div>
    </aside>
    <main>
      <div className="page-heading"><div><p className="eyebrow"><span /> {lab ? "FORECAST RESEARCH / GERMANY" : "MARKET REPLAY / GERMANY"}</p>
        <h1>{view === "Command center" ? "Trading command center" : view}</h1>
        <p className="subtitle">{lab ? "Adaptive forecasting and model diagnostics" :
          run === "demo" ? "Illustrative market data · live calculations from the research engine" :
          [state.meta?.source_name ?? "Historical research replay", state.meta?.target_name,
            state.meta?.training_end && "Fit cutoff " + state.meta.training_end.slice(0, 10) + " UTC"].filter(Boolean).join(" · ")}</p>
      </div>{!lab && <div className="time-stamp"><Clock3 size={15} /><div><b>{clock(state.at)}</b><span>{day(state.at)} · Berlin</span></div></div>}</div>
      {!lab && <div className="control-bar" aria-label="Replay configuration">
        <label><span>DATA MODE</span><select aria-label="Data mode" value={run} onChange={e => setDataset(e.target.value)}>
          {(runs.value.runs.length > 1 ? runs.value.runs : [demoRun,
            {id:"historical",mode:"HISTORICAL REPLAY",available:false,batteries:[],policies:[]},
            {id:"live",mode:"LIVE DATA",available:false,batteries:[],policies:[]}]).map(r =>
            <option key={r.id} value={r.id} disabled={!r.available}>{r.mode + (!r.available ? " · unavailable" : "")}</option>)}
        </select><ChevronDown size={13} /></label>
        <label><span>FORECAST POLICY</span><select aria-label="Forecast policy" value={policy} onChange={e => setPolicy(e.target.value)}>
          {selectedRun.policies.map(k => <option key={k} value={k}>{runs.value.policies[k] ?? k}</option>)}</select><ChevronDown size={13} /></label>
        <label><span>BATTERY</span><select aria-label="Battery configuration" value={battery} onChange={e => setBattery(e.target.value)}>
          {selectedRun.batteries.map(k => <option key={k} value={k}>{k === "recorded" ? "Recorded asset" : "1 MW / " + k[0] + " MWh"}</option>)}</select><ChevronDown size={13} /></label>
        <label className="date-control"><span>SESSION DATE · UTC</span><input aria-label="Session date UTC" type="date"
          value={dateValue} min={state.meta && new Date(state.meta.start).toISOString().slice(0,10) || undefined}
          max={state.meta && new Date(state.meta.end).toISOString().slice(0,10) || undefined}
          onChange={e => changeDate(e.target.value)} /><CalendarDays size={13} /></label>
        <ReplayRange start={start} end={end} custom={from !== null}
          onApply={changeRange} onReset={() => {setFrom(null);setTo(null);}} />
      </div>}
      {!lab && state.meta?.target_release_rule && <div className="historical-provenance">
        <span>{state.meta.target_name} release rule · {state.meta.target_release_rule}</span>
        <span>{state.meta.execution}</span>
      </div>}
      <AnimatePresence mode="wait" initial={false}><motion.div key={view} initial={{opacity:0,y:5}}
        animate={{opacity:1,y:0}} exit={{opacity:0,y:-4}} transition={{duration:.17}}>
        {view === "Command center" && <>
          <StatBar state={state} />
          <div className="primary-grid"><MarketChart state={state} onInspect={setDetail} /><Arena state={state} inspect={setDetail} /></div>
          <Playback replay={replay} start={start} end={end} />
          <div className="detail-grid"><Intelligence state={state} inspect={setDetail} /><BatteryTwin state={state} /></div>
          <div className="detail-grid"><Fundamentals state={state} /><Opportunity state={state} /></div>
          <div className="detail-grid"><RaceChart state={state} /><EventFeed state={state} inspect={setDetail} /></div>
        </>}
        {view === "Strategy race" && <><Playback replay={replay} start={start} end={end} />
          <RaceChart state={state} /><RaceTable state={state} /></>}
        {view === "Case studies" && <Cases run={run} policy={policy} battery={battery} open={item => {
          setFrom(null);setTo(null);setView("Command center");
          replay.setPresentation(true);replay.seek(item.at - 30 * 60000, true);
        }} />}
        {view === "Research" && <Research run={run} battery={battery} />}
        {lab && <ResearchLab openReplay={()=>{
          setDataset("historical");
          setView("Command center");
        }} />}
      </motion.div></AnimatePresence>
      {!lab && <footer><span><ArrowLeft size={13} /> Rewind restores recorded state</span>
        <label><input type="checkbox" checked={replay.presentation} onChange={e => replay.setPresentation(e.target.checked)} /> Presentation mode</label>
        <span className="push">{run === "demo" ? "Synthetic demonstration · no empirical claims" : "Historical artifact replay"}</span></footer>}
    </main>
    <dialog ref={modal} onClose={() => setDetail(null)} aria-label="Recorded decision detail">
      <button className="icon-btn close-dialog" aria-label="Close event details" onClick={() => setDetail(null)}><X size={18} /></button>
      {detail && <Audit event={detail} />}
    </dialog>
  </div>;
}
