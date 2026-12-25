import { useMemo } from "react";
import type { CSSProperties } from "react";
import { motion, useReducedMotion } from "framer-motion";
import {
  Activity, ArrowDown, ArrowDownLeft, ArrowLeftRight, ArrowRight, ArrowUpRight, BatteryCharging,
  ChartNoAxesCombined, ChevronRight, CircleCheck, Crosshair, GitFork, Layers3, Radio,
  Sparkles, Sun, Wind, Zap,
} from "lucide-react";
import {
  array, clock, expertColor, expertName, experts, fmt, money, number, obj, percent, signed, text,
  tradingNames,
} from "./types";
import type { Data, ReplayEvent, State } from "./types";

const icons = [Wind, Sun, Zap, Activity, Layers3];
const regimeLabels: Record<string, string> = {
  wind: "Wind-driven", solar: "Solar-intensive", scarcity: "Supply tightness",
  momentum: "High momentum", interaction: "Mixed fundamentals",
};
export const regimeLabel = (v: unknown) => regimeLabels[text(v)] ?? "Awaiting signal";
const styles = (color: string) => ({ "--accent": color }) as CSSProperties;

function Spark({ values, color }: { values: unknown[]; color: string }) {
  const y = values.filter(x => number(x) !== null).map(Number);
  if (y.length < 2) return <div className="spark-empty" />;
  const lo = Math.min(...y), scale = Math.max(.1, Math.max(...y) - lo);
  const points = y.map((v, i) => (i * 65 / (y.length - 1)) + "," + (20 - (v - lo) / scale * 16));
  return <svg className="spark" viewBox="0 0 65 23" aria-hidden="true">
    <polyline points={points.join(" ")} fill="none" stroke={color} strokeWidth="1.5" />
  </svg>;
}

export function Arena({ state, inspect }: { state: State; inspect: (e: ReplayEvent) => void }) {
  const d = state.last.decision?.data ?? {};
  const audit = obj(d.audit);
  const tracker = array(audit.performance_state);
  const weight = array(d.weights);
  const relevance = array(d.relevance);
  const prices = array(d.experts);
  const mae = array(audit.rolling_expert_errors);
  const ranks = mae.map((x, i) => ({ n: number(x), i })).filter(x => x.n !== null)
    .sort((a, b) => Number(a.n) - Number(b.n)).map(x => x.i);
  const recent = state.events.filter(e => e.kind === "decision").slice(-16);
  const lowMotion = useReducedMotion();
  return <section className="panel expert-panel">
    <div className="panel-title"><div className="title-icon"><Crosshair size={17} /></div>
      <div><h2>Expert arena</h2><p>Ranked by released-error MAE</p></div><div className="push arena-count">5 EXPERTS</div></div>
    <div className="expert-list">{experts.map((expert, i) => {
      const Icon = icons[i];
      const current = expert.id === d.driver;
      const rank = ranks.indexOf(i);
      return <button key={expert.id} className={"expert-card " + (current ? "expert-active" : "")}
        style={styles(expert.color)} onClick={() => state.last.decision && inspect(state.last.decision)}
        aria-label={expert.name + " expert decision inputs"}>
        <div className="expert-row">
          <div className="expert-icon"><Icon size={16} /></div>
          <div className="expert-name"><b>{expert.name}</b><span>{expert.detail}</span></div>
          {current ? <span className="selected-tag">{state.meta?.policy.endsWith("3") || state.meta?.policy.endsWith("5") ? "LEAD" : "ACTIVE"}</span> : null}
          <div className="expert-price">{fmt(prices[i])}</div><span className="expert-rank">{rank >= 0 ? "#" + (rank + 1) : "—"}</span>
        </div>
        <div className="expert-stats"><span>MAE <b>{fmt(mae[i])}</b></span><span>Rel. <b>{percent(relevance[i])}</b></span>
          <span>n <b>{fmt(obj(tracker[i]).count, 0)}</b></span>
          <Spark color={expert.color} values={recent.map(e => array(obj(e.data.audit).rolling_expert_errors)[i])} />
          <b className="expert-weight" title="Forecast contribution">{percent(weight[i])}</b></div>
        <div className="expert-track"><motion.div initial={false}
          animate={{ width: Math.min(1, Math.max(0, number(weight[i]) ?? 0)) * 100 + "%" }}
          transition={{ duration: lowMotion ? 0 : .35 }} /></div>
      </button>;
    })}</div>
  </section>;
}

export function Intelligence({ state, inspect }: { state: State; inspect: (e: ReplayEvent) => void }) {
  const d = state.last.decision?.data ?? {};
  const w = array(d.weights);
  return <section className="panel intelligence">
    <div className="panel-title"><div className="title-icon"><GitFork size={17} /></div>
      <div><h2>Decision flow</h2><p>Expert contribution to the issued forecast</p></div>
      <button className="small push" disabled={!state.last.decision}
        onClick={() => state.last.decision && inspect(state.last.decision)}>Inspect math <ChevronRight size={13} /></button></div>
    <div className="flow-map"><span className="flow-source"><Radio size={16} /> Fundamentals</span>
      <div className="flow-experts">{experts.map((expert, i) => {
        const weight = number(w[i]) ?? 0;
        const Icon = icons[i];
        return <div className="flow-line" key={expert.id} style={styles(expert.color)}>
          <span><Icon size={14} />{expert.name}</span>
          <div className="link" style={{ height: 1 + weight * 5, opacity: .23 + weight * .77 }}>
            {weight > .001 && <i />}</div><b>{percent(w[i])}</b>
        </div>;
      })}</div>
      <div className="flow-output">
        <span className="flow-source"><GitFork size={14} /> Adaptive engine</span>
        <span className="flow-target"><Sparkles size={15} /> Final forecast <b>{fmt(d.prediction)}</b></span>
        <span className="flow-source"><BatteryCharging size={14} /> BESS optimizer</span>
      </div></div>
  </section>;
}

export function Fundamentals({ state }: { state: State }) {
  const sample = state.events.filter(e => e.kind === "decision").slice(-20);
  const d = state.last.decision?.data;
  const m = obj(d?.market);
  const idaep = state.meta?.target_name === "ID-AEP";
  const rows = idaep ? [
    {label:"IFS wind forecast", key:"wind_speed_ms", color:"#3bd6f2", scale:1, unit:"m/s"},
    {label:"IFS irradiance forecast", key:"shortwave_radiation_wm2", color:"#f5be59", scale:1, unit:"W/m²"},
    {label:"IFS temperature forecast", key:"temperature_c", color:"#8db1ed", scale:1, unit:"°C"},
    {label:"IFS cloud cover forecast", key:"cloud_cover_pct", color:"#ac92fa", scale:1, unit:"%"},
    {label:"Day-ahead price change", key:"auction_price_change_60m", color:"#45dda9", scale:1, unit:"EUR/MWh"},
  ] : [
    {label:"Wind forecast", key:"wind_forecast_mw", color:"#3bd6f2", scale:1000, unit:"GW", extra:m.wind_penetration},
    {label:"Solar forecast", key:"solar_forecast_mw", color:"#f5be59", scale:1000, unit:"GW", extra:m.solar_penetration},
    {label:"Demand forecast", key:"load_forecast_mw", color:"#8db1ed", scale:1000, unit:"GW"},
    {label:"Residual load", key:"residual_load_mw", color:"#f37085", scale:1000, unit:"GW"},
    {label:"Supply margin", key:"supply_margin_mw", color:"#f58c91", scale:1000, unit:"GW"},
    {label:"Price momentum", key:"price_change_60m", color:"#45dda9", scale:1, unit:"EUR/MWh"},
    {label:"Price volatility", key:"price_volatility", color:"#ac92fa", scale:1, unit:"EUR/MWh"},
  ];
  return <section className="panel fundamentals"><div className="panel-title">
    <div className="title-icon"><ChartNoAxesCombined size={17} /></div><div><h2>Market regimes</h2>
      <p>Issuer-time market fundamentals</p></div>
    <span className="state-pill push" style={styles(expertColor(d?.regime))}>{regimeLabel(d?.regime)}</span></div>
    <div className="fund-grid">{rows.map(row => {
      const value = number(m[row.key]);
      return <div className="fund-row" key={row.key}><div><span>{row.label}</span>
        <b>{fmt(value === null ? null : value / row.scale)} <small>{row.unit}</small></b></div>
        <Spark values={sample.map(e => obj(e.data.market)[row.key])} color={row.color} />
        {"extra" in row && <small className="fund-share">{percent(row.extra)} of load</small>}</div>;
    })}</div>
  </section>;
}

export function BatteryTwin({ state }: { state: State }) {
  const b = state.last.battery?.data ?? {};
  const asset = state.meta?.config?.battery ?? {};
  const market = obj(state.last.decision?.data.market);
  const energy = number(b.energy_end) ?? (number(asset.initial_soc) !== null && state.meta?.capacity
    ? Number(asset.initial_soc) * state.meta.capacity : null);
  const capacity = state.meta?.capacity;
  const soc = energy !== null && capacity ? energy / capacity : null;
  const charge = number(b.charge_mw) ?? 0, discharge = number(b.discharge_mw) ?? 0;
  const mode = charge > .001 ? "Charging" : discharge > .001 ? "Discharging" : "Standby";
  const low = useReducedMotion();
  const enabled = Boolean(state.meta?.active_trading);
  const cap = capacity && number(asset.max_soc) !== null && energy !== null
    ? Math.max(0, capacity * Number(asset.max_soc) - energy) : null;
  const canSell = capacity && number(asset.min_soc) !== null && energy !== null
    ? Math.max(0, energy - capacity * Number(asset.min_soc)) * (number(asset.eta_discharge) ?? 1) : null;
  return <section className="panel twin-panel"><div className="panel-title">
    <div className="title-icon"><BatteryCharging size={17} /></div>
    <div><h2>Battery digital twin</h2><p>{fmt(capacity, 0)} MWh · delivered physical state</p></div>
    <span className={"state-pill push " + mode.toLowerCase()}>{enabled ? mode : "Unavailable"}</span></div>
    <div className={"battery-scene " + mode.toLowerCase()}>
      <div className="network-fundamentals" aria-label="Market forecast signals">
        <span><Wind size={13} /><b>{fmt(number(market.wind_forecast_mw) === null ? null : Number(market.wind_forecast_mw) / 1000)} GW</b></span>
        <span><Sun size={13} /><b>{fmt(number(market.solar_forecast_mw) === null ? null : Number(market.solar_forecast_mw) / 1000)} GW</b></span>
        <span><Activity size={13} /><b>{fmt(number(market.load_forecast_mw) === null ? null : Number(market.load_forecast_mw) / 1000)} GW</b></span>
      </div>
      <div className="energy-label"><Zap size={19} /><span>GRID</span></div>
      <div className="battery-link"><i /><i /><i /></div>
      <div className="battery-pack">
        <motion.div className="battery-level" initial={false} animate={{ width: (soc ?? 0) * 100 + "%" }}
          transition={{ duration: low ? 0 : .45 }} />
        <div className="battery-grid" />
        <div className="battery-read"><b>{percent(enabled ? soc : null)}</b><span>{fmt(enabled ? energy : null, 2)} MWh</span></div>
      </div>
      <div className="twin-direction">{mode === "Charging" ? <ArrowDownLeft size={17} /> : mode === "Discharging" ?
        <ArrowUpRight size={17} /> : <ArrowLeftRight size={17} />}</div>
    </div>
    <div className="twin-metrics">
      <div><span>Charge power</span><b>{fmt(b.charge_mw, 2)} MW</b></div><div><span>Discharge power</span><b>{fmt(b.discharge_mw, 2)} MW</b></div>
      <div><span>Headroom</span><b>{fmt(enabled ? cap : null, 2)} MWh</b></div><div><span>Exportable</span><b>{fmt(enabled ? canSell : null, 2)} MWh</b></div>
      <div><span>Committed</span><b>{signed(state.last.commitment?.data.committed_mw, 2)} MW</b></div>
      <div><span>Delivery losses</span><b>{fmt(b.loss_mwh, 3)} MWh</b></div>
    </div>
  </section>;
}

export function Opportunity({ state }: { state: State }) {
  const forecast = state.last.decision?.data ?? {};
  const opportunity = state.last.order?.data ?? {};
  const solver = state.last.optimizer?.data ?? {};
  const fill = state.last.fill?.data ?? {};
  const preview = number(opportunity.forecast_price) ?? number(forecast.prediction);
  const reference = number(state.last.outcome?.data.price);
  const execution = state.meta?.config?.execution ?? {};
  const battery = state.meta?.config?.battery ?? {};
  const side = number(opportunity.delta_mw);
  const fees = side === null ? null : execution[side > 0 ? "sell_fee" : "buy_fee"];
  const unavailable = state.meta?.target_name === "ID-AEP" && !state.meta?.active_trading;
  return <section className="panel opportunity"><div className="panel-title">
    <div className="title-icon"><Zap size={17} /></div>
    <div><h2>Optimizer view</h2><p>{unavailable ? state.meta?.execution : "Forecast opportunity and execution trace"}</p></div></div>
    <div className="op-grid">
      {[
        ["Last revealed " + (state.meta?.target_name ?? "ID1"), fmt(reference)], ["Upcoming forecast", fmt(preview)],
        ["Forecast − revealed", signed(preview !== null && reference !== null ? preview-reference : null)],
        ["Optimization horizon", fmt(state.meta?.config?.policy?.horizon_hours, 0) + " h"],
        ["Fee assumption", fmt(fees) + " EUR/MWh"], ["Degradation", fmt(battery.degradation_eur_mwh) + " EUR/MWh"],
      ].map(([label, value]) => <div key={label}><span>{label}</span><b>{value}</b></div>)}
    </div>
    <div className="execution-trace">
      <div><span>Submitted order</span><b>{side === null ? "—" : (side > 0 ? "Sell " : "Buy ") + fmt(Math.abs(side), 2) + " MW"}</b></div>
      <div><span>Latest execution</span><b>{text(fill.status).replaceAll("_", " ") || "—"}</b></div>
      <div><span>Latest fill price</span><b>{number(fill.price) === null ?
        (Number(fill.mwh) > 0 ? "Index proxy" : "—") : fmt(fill.price) + " EUR/MWh"}</b></div>
      <div><span>Plan objective</span><b>{money(solver.objective_eur, 2)}</b></div>
      <div><span>Simulated P&amp;L</span><b>{money(state.last["pnl:" + state.meta?.active_trading]?.data.total, 2)}</b></div>
    </div>
  </section>;
}

function eventText(e: ReplayEvent) {
  const d = e.data;
  if (e.kind === "switch") return expertName(d.from) + " → " + expertName(d.to) +
    (d.hard === false ? " · mixture lead" : "");
  if (e.kind === "regime") return regimeLabel(d.regime) + " became most relevant";
  if (e.kind === "drift") return "Forecast error drift flagged";
  if (e.kind === "bias") return "Research bias correction · " + signed(d.correction_eur_mwh) + " EUR/MWh";
  if (e.kind === "outcome") {
    const evaluated = obj(d.phase6_hard_evaluation);
    const context = d.price_spike ? "Price spike" : Number(d.price)<0 ? "Negative target" : "Target observed";
    const result = evaluated.is_optimal===true ? " · hard selection tied best" :
      (number(evaluated.missed_improvement)??0) >= 25 ? " · missed switch" : "";
    return context + " · " + fmt(d.price) + " EUR/MWh" + result;
  }
  if (e.kind === "order") return (Number(d.delta_mw) < 0 ? "Buy" : "Sell") + " order submitted";
  if (e.kind === "fill") {
    const delivery = typeof d.delivery_start === "string" ? Date.parse(d.delivery_start) : 0;
    return text(d.side).replace(/^./, c => c.toUpperCase()) + " " +
      (text(d.status).replaceAll("_", " ") || "—") + (delivery ? " · delivers " + clock(delivery).slice(0, 5) : "");
  }
  if (e.kind === "battery") return (Number(d.charge_mw) > 0 ? "Charge" : "Discharge") + " delivered";
  if (e.kind === "pnl") return "Simulated P&L posted · " + money(d.profit, 2);
  return "Forecast issued";
}

export function EventFeed({ state, inspect }: { state: State; inspect: (e: ReplayEvent) => void }) {
  const events = useMemo(() => state.events.filter(e =>
    ["switch", "regime", "drift", "bias", "outcome", "order", "fill"].includes(e.kind)
    || (e.kind === "battery" && Number(e.data.charge_mw) + Number(e.data.discharge_mw) > .0001)
    || (e.kind === "pnl" && e.data.strategy === state.meta?.active_trading && Math.abs(Number(e.data.profit)) > .01)
  ).slice(-12).reverse(), [state.events, state.meta]);
  return <section className="panel event-panel"><div className="panel-title"><div className="title-icon"><Radio size={17} /></div>
    <div><h2>Decision feed</h2><p>Events as they become observable</p></div><span className="push feed-indicator" /></div>
    <div className="event-list">{events.length ? events.map(e => <button key={e.seq} onClick={() => inspect(e)}>
      <time>{clock(e.at)}</time><i className={"event-dot " + e.kind} /><span>{eventText(e)}</span><ChevronRight size={13} />
    </button>) : <div className="chart-empty">Awaiting replay events</div>}</div>
  </section>;
}

export function RaceTable({ state }: { state: State }) {
  const rows = Object.entries(state.last).filter(([key]) => key.startsWith("pnl:"))
    .map(([, e]) => e.data).filter(d => ["T03", "T04", "T05", "T06", "T09", "T10", "T12"].includes(text(d.strategy)))
    .sort((a, b) => Number(b.total) - Number(a.total));
  const baseline = number(state.last["pnl:T04"]?.data.total);
  return <section className="panel standings"><div className="panel-title"><div className="title-icon"><CircleCheck size={17} /></div>
    <div><h2>Strategy standings</h2><p>Settled replay results at the current clock</p></div></div>
    <div className="table-scroll"><table><thead><tr>{["Rank", "Strategy", "Net P&L", "vs. XGBoost", "Daily", "Fees", "Degradation", "Drawdown", "Cycles"].map(x => <th key={x}>{x}</th>)}</tr></thead>
      <tbody>{rows.map((d, i) => {
        const total = number(d.total);
        const up = baseline !== null && total !== null ? total - baseline : null;
        return <tr key={text(d.strategy)}><td>{String(i + 1).padStart(2, "0")}</td><td>{tradingNames[text(d.strategy)]}
          {d.strategy === "T12" ? <small> · hindsight</small> : null}</td><td>{money(total)}</td>
          <td className={Number(up) >= 0 ? "gain" : "loss"}>{signed(up, 0)}</td><td>{money(d.daily)}</td>
          <td>{money(d.fees)}</td><td>{money(d.degradation)}</td><td>{money(d.drawdown)}</td><td>{fmt(d.cycles, 2)}</td></tr>;
      })}</tbody></table>{!rows.length && <div className="chart-empty">No settled observations at this clock</div>}</div>
  </section>;
}

export function Audit({ event }: { event: ReplayEvent }) {
  const d = event.data;
  const audit = obj(d.audit);
  return <>
    <div className="audit-summary"><ArrowDown size={16} /><span>{clock(event.at)} · {event.kind.replaceAll("_", " ")}</span></div>
    <h3>{event.kind === "decision" ? "Issued forecast" : eventText(event)}</h3>
    {Object.keys(audit).length > 0 && <div className="table-scroll"><table>
      <thead><tr>{["Expert", "Recent MAE", "EWMA", "Prior", "Gate", "Score", "Penalty"].map(x => <th key={x}>{x}</th>)}</tr></thead>
      <tbody>{experts.map((x, i) => <tr key={x.id}><td style={{color:x.color}}>{x.name}</td>
        <td>{fmt(array(audit.rolling_expert_errors)[i])}</td><td>{fmt(array(audit.ewma_expert_errors)[i])}</td>
        <td>{fmt(array(audit.historical_performance_priors)[i])}</td><td>{fmt(array(audit.fundamental_gating_scores)[i], 3)}</td>
        <td>{fmt(array(audit.combined_expert_scores)[i], 3)}</td><td>{fmt(array(audit.hard_switching_penalties)[i], 3)}</td></tr>)}</tbody>
    </table></div>}
    {text(d.reason) && <p className="audit-reason">{text(d.reason).replaceAll("_", " ")}.
      {d.hard !== false && <> Error contribution {signed(audit.score_gain_from_error, 3)} · regime
        contribution {signed(audit.score_gain_from_relevance, 3)} · hysteresis {fmt(audit.hysteresis_threshold, 3)}.</>}</p>}
    <details><summary>Recorded event payload</summary><pre>{JSON.stringify(d, null, 2)}</pre></details>
  </>;
}
