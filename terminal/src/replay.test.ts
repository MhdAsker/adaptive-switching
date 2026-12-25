import { describe, expect, it } from "vitest";
import { applyPacket, empty } from "./replay";
import type { EventKind, Packet, ReplayEvent } from "./types";

const event = (seq: number, at: number, kind: EventKind, data = {}): ReplayEvent => ({ seq, at, kind, data });
const packet = (type: Packet["type"], at: number, cursor: number, events: ReplayEvent[]): Packet =>
  ({ type, at, cursor, events, request: 1 });

describe("causal replay state", () => {
  it("drops payloads beyond the clock and deduplicates cursor overlap", () => {
    const issued = event(0, 100, "decision");
    const target = event(1, 200, "outcome", { price: 37 });
    const first = applyPacket(empty, packet("snapshot", 100, 1, [issued, target]));
    expect(first.events).toEqual([issued]);
    expect(first.last.outcome).toBeUndefined();
    const second = applyPacket(first, packet("delta", 200, 2, [issued, target]));
    expect(second.events).toEqual([issued, target]);
    expect(second.last.outcome).toBe(target);
    expect(applyPacket(second, packet("delta", 100, 1, [issued]))).toBe(second);
  });

  it("rewinds both settlement and higher-frequency state", () => {
    const issued = event(0, 100, "decision");
    const pnl = event(1, 200, "pnl", { strategy: "T09", total: 20 });
    const later = applyPacket(empty, packet("snapshot", 200, 2, [issued, pnl]));
    expect(later.last["pnl:T09"]).toBe(pnl);
    const rewound = applyPacket(later, packet("snapshot", 100, 1, [issued]));
    expect(rewound.events).toEqual([issued]);
    expect(rewound.last["pnl:T09"]).toBeUndefined();
  });
});
