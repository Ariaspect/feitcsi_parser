import { useEffect, useRef, useState } from "react";

import { ChartBusy } from "@/components/ChartBusy";
import { Button } from "@/components/ui/button";
import { fetchTfmPhys, type TfmPhys } from "./api";
import { Chart } from "./Chart";
import { PERSON, VerdictChip, WindowNav, bridge, finite, sparse } from "./ModelCommon";

// The Physics tab (/api/tfm-phys): the final model -- seq13pw, 13F on the Realtime tab -- on one 61-s window of the
// open capture. Its 13 per-second channels, raw and calibrated against the room's reference minutes, and its verdict:
// one Transformer net (seed 0) trained on the whole window with SWA, person if P > 0.5. A window under 30 Hz is
// flagged: training left such windows out, and the streaming deployment does not judge them.

const DESCRIPTION: Record<string, string> = {
  s025: "Median step |r(t) − r(t − 0.25 s)| / (|r(t)| + |r(t − 0.25 s)|) over subcarriers, one value a second: fast motion.",
  s2: "The same step at a 2 s gap.",
  lgrow:
    "log of the 5 s step over the 0.25 s step, not calibrated. A displacement smaller than a wavelength — breathing, posture — keeps growing from 0.25 s to 5 s; " +
    "blade vibration, a moving vacuum (more than λ/2 within 0.25 s) and noise stay flat. Empty room and static fan ≈ 0, still person 0.05–0.26.",
  g15_res:
    "2 s step of the direct-path-gated signal (g15) after its two strongest 1 s high-passed directions are projected out. " +
    "Blades or a vacuum in one spot move only those few patterns; a person spreads over many. env1 static fan 0.028 and vacuum 0.029 ≈ empty 0.024.",
  sT: "Step at one swing period T. A fan alone comes back after one swing; a person does not.",
  u_g15v: "g15_res with swing_a × its swing-phase average removed too: the reflection change that is not locked to the fan's swing.",
  pk_w:
    "FarSense breathing peak after w × the swing-phase average is subtracted, w = max(swing_a, swing_ab). " +
    "Only as much swing as is seen comes out: with no fan (w = 0) it equals the plain peak, so a still person's breathing is kept.",
  bs_w: "Breathing prominence of the subcarrier-pattern components on the same w-subtracted signal.",
  rpm: "FarSense breathing rate (not calibrated).",
  bs_f: "Frequency of the strongest breathing line (not calibrated).",
  plf_res: "Phase-locked fraction on the fan-subspace residual: how much of the 0.25 s motion energy repeats at the same swing phase (not calibrated).",
  plf_g: "Phase-locked fraction on the full signal (not calibrated).",
  swing_ab:
    "Share of the breathing-band change (1 s minus 6 s moving average) locked to the swing phase, above the chance share of independent cycles, in [0, 1]; " +
    "one value per window, not calibrated. The evidence that a swing is there: rotating fan 0.51–0.99, people / empty / vacuum 0–0.08.",
};

const sec = (v: number | null | undefined): string => (v == null || !Number.isFinite(v) ? "—" : v < 0.1 ? `${(v * 1e3).toFixed(1)} ms` : `${v.toFixed(2)} s`);

export function Physics({ path, dark }: { path: string; dark: boolean }) {
  const [win, setWin] = useState(0);
  const [data, setData] = useState<TfmPhys | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [view, setView] = useState<"calibrated" | "raw">("calibrated");

  const holder = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(880);
  useEffect(() => {
    const node = holder.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(320, Math.floor(entry.contentRect.width))));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => setWin(0), [path]);

  useEffect(() => {
    const controller = new AbortController();
    setBusy(true);
    fetchTfmPhys(path, win, controller.signal)
      .then((d) => { setData(d); setError(null); })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setData(null);
        setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => { if (!controller.signal.aborted) setBusy(false); });
    return () => controller.abort();
  }, [path, win]);

  const cols = width >= 1200 ? 3 : width >= 760 ? 2 : 1;
  const panelWidth = Math.floor((width - 16 * (cols - 1)) / cols);
  const grid = view === "calibrated" && data?.calibrated ? data.calibrated : data?.raw;
  const calibrated = new Set(data?.calibrated_channels ?? []);
  const refN = data?.reference?.minutes.length ?? 5;

  return (
    <div className="space-y-4" ref={holder}>
      <section className="space-y-3 rounded-md border p-3">
        <div className="flex flex-wrap items-baseline gap-2">
          <span className="text-sm font-semibold">Physics channels — the final model (seq13pw, 13F)</span>
          <span className="text-[11px] text-muted-foreground">
            1 token a second, one encoder layer (d 16) · one net per fold, never trained on the room it judges
            {data && (
              ` · seed ${data.model.seed}, trained on whole ${data.model.training.window_tokens}-token windows with SWA (epochs ${data.model.training.swa_epochs.join("–")})` +
              ` · one P per window, person if P > ${data.threshold} · windows under ${data.model.verdict.min_rate_hz} Hz not judged in streaming`
            )}
          </span>
          {busy && data && <span className="text-[11px] text-muted-foreground">updating…</span>}
        </div>
        <p className="text-[11px] text-muted-foreground leading-relaxed">
          The channels measure the physical difference between a person and a machine (a fan, a robot vacuum) rather than how
          much moves: whether the change grows with the gap (displacement vs vibration), whether it is confined to a few fixed
          patterns (a compact scatterer), whether it comes back every swing (a fan) — and they give the swing evidence, so the
          network learns how much of the swing to subtract from the breathing channels. No hand-set threshold anywhere.
        </p>
        {error ? (
          <div className="text-muted-foreground text-sm">No verdict for this window — {error}</div>
        ) : !data ? (
          <ChartBusy busy empty height={90} label="computing the physics channels" />
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-3">
              <WindowNav windows={data.windows} win={win} setWin={setWin} />
              <span className="text-[11px] text-muted-foreground tabular-nums">
                {data.window_s[0].toFixed(0)}–{data.window_s[1].toFixed(0)} s · swing period T {data.swing_period_s == null ? "—" : `${data.swing_period_s.toFixed(1)} s`}
                {" "}· swing_a {data.swing_a == null ? "—" : data.swing_a.toFixed(2)} · swing_ab {data.swing_ab == null ? "—" : data.swing_ab.toFixed(2)}
                {" "}· removed w = {data.w == null ? "—" : data.w.toFixed(2)} of the swing-phase average
              </span>
            </div>
            {data.room ? (
              <div className="text-[11px] text-muted-foreground">
                room <b className="text-foreground">{data.room.room}</b> ({data.room.source}) · judged by the net trained on{" "}
                <b className="text-foreground">{(data.verdict?.trained_on ?? []).join(" + ")}</b> — it never saw this room ·{" "}
                <span title={data.reference ? `${data.reference.kind}: ${data.reference.minutes.join(", ")}` : undefined}>
                  {data.room.fold === "scnC" ? (
                    <>calibrated with the room&apos;s <b className="text-foreground">{refN} install empty minutes</b></>
                  ) : (
                    <>calibrated with the room&apos;s <b className="text-foreground">label-free low-P5 reference</b>: the {refN} minutes of the room with the lowest P, picked without labels</>
                  )}
                </span>
                {data.reference_minute && <b className="text-foreground"> · this window is one of those minutes: judged with the other {refN - 1}</b>}
                {" "}· CSI rate {data.rate_hz == null ? "—" : `${data.rate_hz.toFixed(1)} Hz`}
                {!data.rate_ok && <b className="text-destructive"> · under {data.min_rate_hz} Hz: the final model was trained without such windows (the Realtime tab does not judge them)</b>}
              </div>
            ) : (
              <div className="text-[11px] text-muted-foreground">Room unknown — no reference to calibrate against, so no verdict.</div>
            )}
            {data.verdict && <VerdictChip p={data.verdict.p} label={data.verdict.label} threshold={data.threshold} truth={data.truth} />}
            <div className="text-[11px] text-muted-foreground tabular-nums">
              computed on this server: {Object.entries(data.timings).map(([k, v]) => `${k} ${sec(v)}`).join(" · ")}
            </div>
          </>
        )}
      </section>

      {data && (
        <section className="space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
            <span className="text-sm font-semibold text-foreground">The inputs ({data.channels.length} channels × {data.model.training.window_tokens} s)</span>
            <Button variant={view === "calibrated" ? "default" : "outline"} size="sm" className="h-6 px-2 text-[11px]"
                    disabled={!data.calibrated} onClick={() => setView("calibrated")}>calibrated (model input)</Button>
            <Button variant={view === "raw" ? "default" : "outline"} size="sm" className="h-6 px-2 text-[11px]"
                    onClick={() => setView("raw")}>raw</Button>
            <span>
              calibrated: log on {data.log_channels.join(", ")}; then (x − the reference minutes&apos; median) ÷ (their MAD × 1.4826,
              shrunk halfway, geometrically, to the training rooms&apos; pool) on {data.calibrated_channels.join(", ")}
            </span>
          </div>
          {grid && (
            <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
              {data.channels.map((c, i) => {
                const vals = grid[i];
                const f = finite(vals);
                const lo = f.length ? Math.min(...f) : 0;
                const hi = f.length ? Math.max(...f) : 1;
                const pad = hi > lo ? 0.08 * (hi - lo) : 0.5;
                const times = vals.map((_, k) => data.window_s[0] + k);
                const isCal = view === "calibrated" && calibrated.has(c);
                const guides = isCal ? [{ value: 0, color: "#9aa5b1", label: "reference median" }] : [];
                const color = c.startsWith("plf") || c === "swing_ab" ? "#b45309" : PERSON;
                const gappy = sparse(vals);
                return (
                  <div key={c} className="space-y-1 min-w-0">
                    <div className="text-xs" title={DESCRIPTION[c]}>
                      <b>{c}</b>{" "}
                      <span className="text-muted-foreground">{f.length} of {vals.length} s with a value{gappy ? " · dots = values, dashed = drawn between them (the model sees the gaps as missing)" : ""}</span>
                    </div>
                    <Chart
                      width={panelWidth} dark={dark} height={120} times={times}
                      domain={[data.window_s[0], data.window_s[0] + vals.length - 1]}
                      yDomain={[lo - pad, hi + pad]} yLabel={isCal ? "z vs reference" : c}
                      series={gappy
                        ? [{ values: bridge(vals), color, width: 1, label: c, dashed: true }]
                        : [{ values: vals, color, width: 1.3, label: c }]}
                      dots={gappy ? { values: vals, colors: vals.map(() => color), radius: 2.5, label: c } : undefined}
                      guides={guides}
                    />
                    <div className="text-[11px] text-muted-foreground leading-snug">{DESCRIPTION[c]}</div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
