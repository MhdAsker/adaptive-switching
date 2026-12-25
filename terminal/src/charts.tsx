import { useEffect, useMemo, useRef, useState } from "react";
import ReactECharts, { exportChart } from "./echarts";
import type { EChartsOption, SeriesOption } from "echarts";
import { Activity, Circle, Download, Maximize2, Minimize2, TrendingUp } from "lucide-react";
import { array, clock, expertColor, expertName, experts, fmt, number, text, tradingNames } from "./types";
import type { Data, ReplayEvent, State } from "./types";

type Point = [number, number];
const shades = { actual: "#43ddc0", adaptive: "#a99afa", day: "#748caf", static: "#dfa86b", phase7:"#83bdff" };
const put = (t: number, x: unknown): Point[] => number(x) === null ? [] : [[t, Number(x)]];

export function marketPoints(events: ReplayEvent[], byDelivery = false) {
  const rows = { actual: [] as Point[], adaptive: [] as Point[], day: [] as Point[], static: [] as Point[], phase7: [] as Point[],
    experts: experts.map(() => [] as Point[]), intervals: [] as [number, number, number][] };
  for (const e of events) {
    const time = byDelivery ? number(e.data.delivery) ?? e.at : e.at;
    if (e.kind === "outcome") rows.actual.push(...put(time, e.data.price));
    if (e.kind !== "decision") continue;
    rows.adaptive.push(...put(time, e.data.prediction));
    rows.day.push(...put(time, e.data.day_ahead));
    rows.static.push(...put(time, e.data.static));
    rows.phase7.push(...put(time, e.data.phase7_forecast));
    array(e.data.experts).forEach((value, i) => rows.experts[i]?.push(...put(time, value)));
    const interval = array(e.data.interval);
    if (number(interval[0]) !== null && number(interval[1]) !== null) {
      rows.intervals.push([time, Number(interval[0]), Number(interval[1])]);
    }
  }
  return rows;
}

const axisTime = (at: number) => clock(at).slice(0, 5);
const tooltip = { trigger: "axis" as const, confine: true, backgroundColor: "#111b2c",
  borderColor: "#293950", textStyle: { color: "#e9eef8", fontSize: 11 },
  axisPointer: { lineStyle: { color: "#637794", type: "dashed" as const } },
};
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const line = (name: string, values: Point[], color: string, width: number, dashed = false,
              area = false): SeriesOption => ({
  name, type: "line", data: values, showSymbol: false, sampling: "lttb",
  lineStyle: { color, width, opacity: width < 1.5 ? .68 : 1, type: dashed ? "dashed" : "solid" },
  itemStyle: { color },
  areaStyle: area ? { color: { type: "linear", x: 0, y: 0, x2: 0, y2: 1,
    colorStops: [{ offset: 0, color: "rgba(57,207,181,.21)" },
      { offset: 1, color: "rgba(57,207,181,.008)" }],
  } } : undefined,
});
const bootGrid = () => ({
  xAxis: { type: "time" as const, axisTick: { show: false }, axisLine: { lineStyle: { color: "#25344d" } },
    axisLabel: { color: "#7f92b0", formatter: axisTime, fontSize: 10 },
    splitLine: { show: true, lineStyle: { color: "#1d2b42", opacity: .65 } } },
  yAxis: { type: "value" as const, scale: true, splitNumber: 4,
    axisLabel: { color: "#8397b3", fontSize: 10 },
    splitLine: { lineStyle: { color: "#213049", type: "dashed" as const } } },
});

export function MarketChart({ state, onInspect }: { state: State; onInspect: (e: ReplayEvent) => void }) {
  const [visible, setVisible] = useState<Record<string, boolean>>({ actual: true, adaptive: true,
    day: true, static: false, phase7:true });
  const isIdaep = state.meta?.target_name === "ID-AEP";
  const [selectedHours, setHours] = useState<number | null>(null);
  const intervals = isIdaep ? [24, 48, 72, 168] : [4, 8, 24];
  const hours = selectedHours !== null && intervals.includes(selectedHours) ? selectedHours : isIdaep ? 72 : 8;
  const [large, setLarge] = useState(false);
  const start = Math.max(state.meta?.start ?? 0, state.at - hours * 3600000);
  const events = useMemo(() => state.events.filter(e => e.at >= start && e.at <= state.at), [state.events, start, state.at]);
  const values = useMemo(() => marketPoints(events, isIdaep), [events, isIdaep]);
  const open = events.some(e => e.kind === "outcome" || e.kind === "decision");
  const selected = text(state.last.decision?.data.driver);
  const observedLabel = "Observed " + (state.meta?.target_name ?? "ID1");
  const option = useMemo<EChartsOption>(() => {
    const markers = events.filter(e => e.kind === "switch" || e.kind === "drift");
    const lookup = new Map<number, number>(values.adaptive);
    const deliveryByIssue = new Map(events.filter(e => e.kind === "decision").map(e => [e.at, number(e.data.delivery)]));
    const plus = markers.flatMap(e => {
      const time = isIdaep ? deliveryByIssue.get(e.at) ?? e.at : e.at;
      const value = lookup.get(time);
      return value === undefined ? [] : [{ value: [time, value],
        itemStyle: { color: e.kind === "drift" ? "#ffae6c" : expertColor(e.data.to) },
        name: e.kind === "drift" ? "Drift alert" : "Switch · " + expertName(e.data.to) }];
    });
    const battery = events.filter(e => e.kind === "battery").flatMap(e => {
      const charge = number(e.data.charge_mw) ?? 0, discharge = number(e.data.discharge_mw) ?? 0;
      const known = values.actual.filter(([t]) => t <= e.at).at(-1)?.[1];
      return known === undefined || Math.max(charge, discharge) < 0.0001 ? [] : [{
        value: [e.at, known], itemStyle: { color: charge > 0 ? "#65b9ff" : "#f2bc71" },
        name: charge > 0 ? "Physical charge" : "Physical discharge",
      }];
    });
    const series: SeriesOption[] = [];
    if (visible.actual) series.push(line(observedLabel, values.actual, shades.actual, 2.4, false, true));
    if (visible.day) series.push(line("Day-ahead", values.day, shades.day, 1.5, true));
    if (visible.static) series.push(line("Static XGBoost", values.static, shades.static, 1.4, true));
    if (visible.adaptive) series.push(line("Adaptive", values.adaptive, shades.adaptive, 2.05));
    if (visible.phase7 && values.phase7.length) series.push(line("Phase 7 exploratory", values.phase7, shades.phase7, 1.8, true));
    experts.forEach((expert, i) => {
      if (visible[expert.id]) series.push(line(expert.name, values.experts[i], expert.color, selected === expert.id ? 2 : 1.2));
    });
    if (visible.adaptive && values.intervals.length) {
      series.push(line("Validated lower", values.intervals.map(([x, lo]) => [x, lo]), "#7791b5", 1, true));
      series.push(line("Validated upper", values.intervals.map(([x, , hi]) => [x, hi]), "#7791b5", 1, true));
    }
    series.push({ name: "Switch / drift", type: "scatter", dimensions: ["time", "price"],
      data: plus, symbol: "diamond", symbolSize: 10, z: 8 });
    series.push({ name: "Physical delivery", type: "scatter", dimensions: ["time", "price"],
      data: battery, symbol: "triangle", symbolSize: 8, z: 6 });
    const opportunities = events.filter(e => e.kind === "order").flatMap(e => {
      const price = number(e.data.forecast_price), side = number(e.data.delta_mw);
      return price === null || side === null ? [] : [{
        value: [e.at, price], itemStyle: { color: side < 0 ? "#65b9ff" : "#f2bc71" },
        name: side < 0 ? "Buy order · forecast price" : "Sell order · forecast price",
      }];
    });
    series.push({name: "Order forecast", type: "scatter", data: opportunities, symbol: "emptyCircle",
      symbolSize: 7, z: 4});
    const axes = bootGrid();
    return {
      animation: !reduced(), animationDuration: 240, animationDurationUpdate: 150,
      grid: { top: 13, left: 47, right: 20, bottom: 31 },
      ...axes, xAxis: { ...axes.xAxis, min: start || undefined,
        max: state.at ? state.at + (isIdaep ? 3600000 : 0) : undefined },
      tooltip: { ...tooltip, valueFormatter: v => fmt(v, 2) + " EUR/MWh" },
      series,
    };
  }, [events, values, start, state.at, selected, visible, observedLabel, isIdaep]);
  const toggle = (id: string) => setVisible(x => ({ ...x, [id]: !x[id] }));
  const onClick = (timestamp: number) => {
    const decision = events.filter(e => e.kind === "decision" &&
      (isIdaep ? number(e.data.delivery) ?? e.at : e.at) <= timestamp).at(-1);
    if (decision) onInspect(decision);
  };
  const legend = [
    { id: "actual", name: observedLabel, color: shades.actual },
    { id: "adaptive", name: "Adaptive", color: shades.adaptive },
    { id: "day", name: "Day-ahead", color: shades.day },
    { id: "static", name: "Static", color: shades.static },
    ...(isIdaep && values.phase7.length ? [{ id:"phase7",name:"Phase 7 exploratory",color:shades.phase7 }] : []),
    ...experts,
  ];
  return <section className={"panel market-panel " + (large ? "expanded-chart" : "")}>
    <div className="panel-title">
      <div className="title-icon"><Activity size={17} /></div>
      <div><h2>Intraday price action</h2><p>{isIdaep ? "German ID-AEP · delivery time · targets appear at release" :
        "DE–LU · EUR/MWh · issuance and release times"}</p></div>
      <div className="panel-tools">
        {intervals.map(h => <button key={h} className={h === hours ? "small active" : "small"} onClick={() => setHours(h)}>{h}h</button>)}
        <button className="icon-btn" aria-label={large ? "Close expanded chart" : "Expand market chart"} onClick={() => setLarge(!large)}>
          {large ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
        </button>
      </div>
    </div>
    <div className="chart-legend">
      {legend.map(item => <button key={item.id} aria-pressed={!!visible[item.id]} onClick={() => toggle(item.id)}
        style={{ color: visible[item.id] ? item.color : undefined }}><Circle size={7} fill="currentColor" />{item.name}</button>)}
    </div>
    <div className="main-chart" data-testid="market-chart">
      {open ? <ReactECharts option={option} onTimeClick={onClick} />
        : <div className="chart-empty">{state.meta ? "Waiting for the first issued forecast" : "Preparing the replay"}</div>}
    </div>
    <RegimeStrip events={events} from={start} to={state.at} />
    <div className="chart-caption"><span><i className="diamond" /> Switch / drift</span>
      <span><i className="triangle" /> Physical delivery</span><span>◦ Order forecast</span>
      <span className="push">Clock time · Europe/Berlin</span></div>
  </section>;
}

function RegimeStrip({ events, from, to }: { events: ReplayEvent[]; from: number; to: number }) {
  const regime = events.filter(e => e.kind === "regime");
  const first = events.find(e => e.kind === "decision")?.data.regime;
  const boundaries: { at: number; regime: unknown }[] = [{at: from, regime: first}];
  for (const mark of regime) {
    if (boundaries.at(-1)?.regime !== mark.data.regime) boundaries.push({at: mark.at, regime: mark.data.regime});
  }
  return <div className="regime-strip"><span>REGIME</span><div className="regime-track">
    {to > from && boundaries.map((item, i) => <div key={i} style={{
      flexGrow: Math.max(0, (boundaries[i + 1]?.at ?? to) - item.at),
      background: item.regime ? expertColor(item.regime) : "#24344e",
    }} title={expertName(item.regime)} />)}
  </div></div>;
}

export function RaceChart({ state }: { state: State }) {
  const colors: Record<string, string> = {T03:"#3bd6f2", T04:"#718bac", T05:"#f5be59",
    T06:"#f37085", T09:"#45dda9", T10:"#ac92fa", T12:"#d0dae8"};
  const option = useMemo<EChartsOption>(() => ({
    ...bootGrid(), animation: !reduced(), animationDurationUpdate: 140,
    grid: { left: 48, right: 15, top: 12, bottom: 48 },
    tooltip: { ...tooltip, valueFormatter: v => "€" + fmt(v, 2) },
    legend: { bottom: 2, textStyle: { color: "#8195b4", fontSize: 10 }, itemWidth: 9, itemHeight: 6 },
    series: Object.entries(state.race).map(([key, events]) => line(tradingNames[key] ?? key,
      events.flatMap(e => put(e.at, e.data.total)), colors[key] ?? "#8b9bb4",
      key === "T09" || key === "T10" ? 2.2 : 1.3, key === "T12")),
  }), [state.race]);
  return <section className="panel race-panel"><div className="panel-title"><div className="title-icon"><TrendingUp size={17} /></div>
    <div><h2>Strategy revenue race</h2><p>Cumulative inventory-adjusted simulated P&amp;L</p></div></div>
    <div className="race-chart">{Object.keys(state.race).length ? <ReactECharts option={option} /> :
      <div className="chart-empty">Awaiting eligible settlement events</div>}</div>
  </section>;
}

const researchMetrics: Record<string, [string, string, string]> = {
  evaluation: ["mae", "strategy_id", "Mean absolute error (EUR/MWh)"],
  behavior: ["mean_weight_turnover", "strategy_id", "Mean weight turnover"],
  statistical_tests: ["mae_diff", "strategy", "Paired MAE difference (EUR/MWh)"],
  monthly: ["mae", "strategy_id", "Monthly mean absolute error (EUR/MWh)"],
  drift_event_study: ["following_mae", "strategy_id", "MAE following alert (EUR/MWh)"],
  shap_summary: ["mean_absolute_shap", "feature", "Mean absolute SHAP contribution"],
  ablations: ["mae", "strategy_id", "Ablation mean absolute error (EUR/MWh)"],
  sensitivity: ["mae", "candidate", "Validation mean absolute error (EUR/MWh)"],
  summary: ["profit_eur", "strategy", "Simulated net profit (EUR)"],
  economic_tests: ["mean_difference_eur", "strategy", "Paired mean daily difference (EUR)"],
  regime_economics: ["profit_eur", "strategy", "Simulated net profit by regime (EUR)"],
  economic_sensitivity: ["profit_eur", "strategy", "Simulated net profit by scenario (EUR)"],
};

export function ResearchChart({ table, rows, mode }: {table: string; rows: Data[]; mode: string}) {
  const metric = researchMetrics[table];
  if (!metric) return null;
  const [key, labelKey, title] = metric;
  const visible = rows.filter(row => number(row[key]) !== null && (!row.slice || row.slice === "overall")).slice(0, 12);
  if (!visible.length) return null;
  const categories = visible.map(row => {
    const code = text(row[labelKey]);
    const qualifier = [row.expert, row.regime, row.factor && [row.factor, row.value].join(" "),
      row.alert_onset].find(x => x != null);
    return qualifier == null ? code : code + " / " + String(qualifier).slice(0, 20);
  });
  const option: EChartsOption = {
    backgroundColor: "#f8fafc", animation: false,
    title: { text: title, subtext: mode, left: 18, top: 10, textStyle: { color: "#16233a", fontSize: 15 },
      subtextStyle: { color: "#4b5c76", fontSize: 10 } },
    grid: { top: 64, left: 15, right: 15, bottom: 14, containLabel: true },
    xAxis: { type: "value", axisLabel: { color: "#4b5c76" }, splitLine: { lineStyle: { color: "#d8e0ea" } } },
    yAxis: { type: "category", inverse: true, data: categories, axisLabel: { color: "#314661" } },
    tooltip: { confine: true, valueFormatter: v => fmt(v, 3) },
    series: [{ type: "bar", name: title, barMaxWidth: 17,
      data: visible.map(row => ({ value: Number(row[key]),
        itemStyle: { color: Number(row[key]) < 0 ? "#a54469" : "#156c87" } })) }],
  };
  return <figure className="research-figure">
    <div className="research-plot"><ReactECharts option={option} /></div>
    <figcaption>{visible.length} plotted rows
      <button className="small" onClick={() => exportChart(option, "gridpulse-" + mode.toLowerCase().replaceAll(" ", "-") + "-" + table)}>
        <Download size={14} /> Export SVG</button>
    </figcaption>
  </figure>;
}
