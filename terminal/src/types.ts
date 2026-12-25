export const experts = [
  { id: "wind", name: "Wind", detail: "Wind generation", color: "#3bd6f2" },
  { id: "solar", name: "Solar", detail: "Solar generation", color: "#f5be59" },
  { id: "scarcity", name: "Scarcity", detail: "Demand & supply", color: "#f37085" },
  { id: "momentum", name: "Momentum", detail: "Market dynamics", color: "#45dda9" },
  { id: "interaction", name: "Multivariate", detail: "Cross-market signals", color: "#ac92fa" },
] as const;

export const tradingNames: Record<string, string> = {
  T01: "Idle", T02: "Day-ahead", T03: "Persistence", T04: "Static XGBoost", T05: "Best expert",
  T06: "Equal-weight", T07: "Error-only", T08: "Fundamental-only", T09: "Hard adaptive",
  T10: "Soft adaptive", T11: "Drift-aware", T12: "Perfect foresight",
};

export type EventKind = "decision" | "outcome" | "switch" | "regime" | "drift" | "bias" | "optimizer"
  | "order" | "fill" | "commitment" | "battery" | "pnl";
export type Scalar = number | string | boolean | null;
export type Data = Record<string, unknown>;
export type ReplayEvent = { seq: number; at: number; kind: EventKind; data: Data };
export type Meta = {
  start: number; end: number; mode: string; title: string; battery: string; policy: string;
  capacity: number | null; execution: string; active_trading: string | null;
  target_name?: string; source_name?: string; training_end?: string; target_release_rule?: string;
  event_count: number; provenance: string; config: Record<string, Record<string, Scalar>>;
};
export type Packet = {
  type: "snapshot" | "delta" | "error"; at: number; cursor: number; events: ReplayEvent[];
  request: number; meta?: Meta; no_next?: boolean; message?: string; more?: boolean;
  presentation_pause?: boolean;
  history?: ReplayEvent[];
};
export type State = { cursor: number; at: number; events: ReplayEvent[];
  last: Record<string, ReplayEvent>; meta: Meta | null; race: Record<string, ReplayEvent[]> };
export type Run = { id: string; mode: string; available: boolean; batteries: string[]; policies: string[] };
export type Case = { kind: string; title: string; description: string; at: number };
export type Table = { id: string; name: string; rows: number };

export const number = (v: unknown): number | null => typeof v === "number" && Number.isFinite(v) ? v : null;
export const fmt = (v: unknown, digits = 1): string => number(v)?.toLocaleString("en-GB", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
}) ?? "—";
export const money = (v: unknown, digits = 0): string => number(v) === null ? "—" : "€" + fmt(v, digits);
export const percent = (v: unknown): string => number(v) === null ? "—" : fmt(Number(v) * 100, 0) + "%";
export const text = (v: unknown): string => typeof v === "string" ? v : "";
export const array = (v: unknown): unknown[] => Array.isArray(v) ? v : [];
export const obj = (v: unknown): Data => v && typeof v === "object" && !Array.isArray(v) ? v as Data : {};
export const expertName = (id: unknown): string => experts.find((item) => item.id === id)?.name ?? "—";
export const expertColor = (id: unknown): string => experts.find((item) => item.id === id)?.color ?? "#7795bc";
export const clock = (at?: number) => at ? new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/Berlin", hour: "2-digit", minute: "2-digit", second: "2-digit",
}).format(at) : "—";
export const day = (at?: number) => at ? new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/Berlin", day: "2-digit", month: "short", year: "numeric",
}).format(at) : "—";
export const signed = (v: unknown, digits = 1): string =>
  number(v) === null ? "—" : (Number(v) > 0 ? "+" : "") + fmt(v, digits);
