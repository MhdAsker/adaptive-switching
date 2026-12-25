import { useCallback, useEffect, useRef, useState } from "react";
import type { Packet, ReplayEvent, State } from "./types";
import { expertName, text } from "./types";

export const empty: State = { cursor: 0, at: 0, events: [], last: {}, meta: null, race: {} };
const latestKey = (e: ReplayEvent) => e.kind === "pnl" ? "pnl:" + text(e.data.strategy) : e.kind;
const raceStrategies = new Set(["T03", "T04", "T05", "T06", "T09", "T10", "T12"]);

export function applyPacket(previous: State, packet: Packet): State {
  if (packet.type === "error") return previous;
  if (packet.type === "delta" && (packet.cursor < previous.cursor || packet.at < previous.at)) {
    return previous;
  }
  const reset = packet.type === "snapshot";
  const last = reset ? {} as State["last"] : { ...previous.last };
  const additions = packet.events.filter(e => e.at <= packet.at && (reset || e.seq >= previous.cursor));
  for (const event of additions) last[latestKey(event)] = event;
  const race = reset ? {} as State["race"] : { ...previous.race };
  const changed: State["race"] = {};
  const seen = new Set<number>();
  for (const event of [...(reset ? packet.history ?? [] : []), ...additions]) {
    const strategy = text(event.data.strategy);
    if (event.kind !== "pnl" || !raceStrategies.has(strategy) || event.at > packet.at || seen.has(event.seq)) continue;
    seen.add(event.seq);
    (changed[strategy] ??= []).push(event);
  }
  for (const [strategy, events] of Object.entries(changed)) {
    const joined = [...(race[strategy] ?? []), ...events];
    race[strategy] = joined.length <= 960 ? joined :
      [...joined.slice(0, -320).filter((_, i) => i % 2 === 0), ...joined.slice(-320)];
  }
  return {
    cursor: packet.cursor, at: packet.at, last, race,
    events: (reset ? additions : [...previous.events, ...additions]).slice(-1800),
    meta: packet.meta ?? previous.meta,
  };
}

export function useReplay(run: string, policy: string, battery: string, end: number | null) {
  const [state, setState] = useState<State>(empty);
  const [status, setStatus] = useState("Connecting");
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1000);
  const [presentation, setPresentation] = useState(false);
  const [notice, setNotice] = useState("");
  const socket = useRef<WebSocket | null>(null);
  const pending = useRef(false);
  const queued = useRef<Record<string, unknown> | null>(null);
  const sequence = useRef(0);
  const playAfter = useRef<number | null>(null);
  const current = useRef(state);
  const resume = useRef<{ run: string; at: number } | null>(null);
  const present = useRef(presentation);
  const endAt = useRef(end);
  const hold = useRef<ReturnType<typeof setTimeout> | null>(null);
  present.current = presentation;
  endAt.current = end;

  const cancelHold = useCallback(() => {
    if (hold.current !== null) clearTimeout(hold.current);
    hold.current = null;
  }, []);

  const send = useCallback((data: Record<string, unknown>, wait = false) => {
    if (socket.current?.readyState !== WebSocket.OPEN) return;
    if (pending.current) {
      if (wait) queued.current = data;
      return;
    }
    pending.current = true;
    const request = ++sequence.current;
    const { autoPlay, ...command } = data;
    if (autoPlay === true) playAfter.current = request;
    socket.current.send(JSON.stringify({ ...command, request }));
  }, []);

  useEffect(() => {
    setPlaying(false);
    setStatus("Connecting");
    setNotice("");
    playAfter.current = null;
    current.current = empty;
    setState(empty);
    let active = true;
    let retry: ReturnType<typeof setTimeout> | undefined;
    function connect() {
      const ws = new WebSocket((location.protocol === "https:" ? "wss:" : "ws:") + "//" + location.host + "/api/replay");
      socket.current = ws;
      pending.current = false;
      queued.current = null;
      ws.onopen = () => {
        setStatus(run === "demo" ? "Loading demonstration" : "Loading replay");
        const at = resume.current?.run === run ? resume.current.at : undefined;
        send({ op: "load", run, policy, battery, ...(at ? { at } : {}) });
      };
      ws.onmessage = ({ data }) => {
        if (!active || ws !== socket.current) return;
        pending.current = false;
        const packet = JSON.parse(data) as Packet;
        const autoPlay = playAfter.current === packet.request;
        if (autoPlay) playAfter.current = null;
        if (packet.type === "error") {
          setStatus(packet.message ?? "Replay unavailable");
          setPlaying(false);
          return;
        }
        if (packet.no_next) setNotice("No matching events ahead");
        else setNotice("");
        const next = applyPacket(current.current, packet);
        current.current = next;
        resume.current = { run, at: next.at };
        setState(next);
        setStatus("Connected");
        const limit = endAt.current ?? next.meta?.end;
        if (autoPlay && !queued.current && (!limit || next.at < limit)) setPlaying(true);
        if (present.current && packet.presentation_pause && !queued.current) {
          setPlaying(false);
          const change = packet.events.find(e => e.kind === "switch" && e.at === next.at);
          setNotice(change ? expertName(change.data.from) + " → " + expertName(change.data.to) +
            " · " + text(change.data.reason).replaceAll("_", " ") : "Forecast error drift flagged");
          cancelHold();
          if (limit && next.at < limit) hold.current = setTimeout(() => {
            hold.current = null;
            setNotice("");
            setPlaying(true);
          }, 1600);
        }
        if (limit && next.at >= limit && !packet.more) setPlaying(false);
        const waiting = queued.current;
        queued.current = null;
        if (waiting) send(waiting);
      };
      ws.onclose = () => {
        if (!active) return;
        cancelHold();
        pending.current = false;
        setPlaying(false);
        setStatus("Connection lost · reconnecting");
        retry = setTimeout(connect, 1200);
      };
      ws.onerror = () => { if (active) setStatus("Replay service unavailable"); };
    }
    connect();
    return () => { active = false; cancelHold(); clearTimeout(retry); socket.current?.close(); };
  }, [run, policy, battery, send, cancelHold]);

  useEffect(() => {
    if (!playing) return;
    const anchor = performance.now();
    const from = current.current.at;
    const timer = setInterval(() => {
      const st = current.current;
      if (!st.meta) return;
      if (hold.current !== null) return;
      const upper = Math.min(endAt.current ?? st.meta.end, Math.round(from + (performance.now() - anchor) * speed));
      send({ op: "advance", at: Math.max(st.at, upper), cursor: st.cursor,
        ...(present.current ? { presentation_from: st.at } : {}) });
    }, 110);
    return () => clearInterval(timer);
  }, [playing, speed, send]);

  const play = (enabled: boolean) => { cancelHold(); playAfter.current = null; setPlaying(enabled); };
  const seek = (at: number, autoPlay = false) => { play(false); send({ op: "seek", at, autoPlay }, true); };
  const jump = (kind: string) => {
    play(false);
    send({ op: "jump", kind, at: current.current.at, cursor: current.current.cursor,
      until: endAt.current }, true);
  };
  return { state, status, notice, playing, setPlaying: play, speed, setSpeed, seek, jump,
    presentation, setPresentation };
}
