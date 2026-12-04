import { Button } from "@/components/ui/button";
import type { ModelTruth } from "./api";

// Pieces of the Physics tab: the verdict chip, the window stepper and the helpers its channel charts draw with.

export const PERSON = "#2f6fed";
const NO_PERSON = "#6b7280";

/** ‹ window k of n › for captures judged in several 61 s windows, one a minute. */
export function WindowNav({ windows, win, setWin }: { windows: [number, number][]; win: number; setWin: (w: number) => void }) {
  if (windows.length <= 1) return null;
  return (
    <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
      <Button variant="outline" size="sm" className="h-7 px-2" disabled={win === 0} onClick={() => setWin(win - 1)}>‹</Button>
      window {win + 1} of {windows.length}
      <Button variant="outline" size="sm" className="h-7 px-2" disabled={win >= windows.length - 1} onClick={() => setWin(win + 1)}>›</Button>
    </span>
  );
}

/** PERSON / NO PERSON chip with P, and how it compares with the capture's label. */
export function VerdictChip({ p, label, threshold, truth }: { p: number; label: number; threshold: number; truth: ModelTruth }) {
  const gt = truth.human == null ? null : truth.human === "person" ? 1 : 0;
  return (
    <span className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
      <span
        className="rounded px-2 py-1 text-sm font-semibold text-white tabular-nums"
        style={{ background: label ? PERSON : NO_PERSON }}
        title={`P(person) > ${threshold} → person`}
      >
        {label ? "PERSON" : "NO PERSON"} · P = {p.toFixed(3)}
      </span>
      {gt != null && <span title={gt === label ? "agrees with the label" : "differs from the label"}>{gt === label ? "✓" : "✗"}</span>}
      <span>
        label: <b className="text-foreground">{truth.human ?? "none"}</b>
        {truth.human_source ? ` · ${truth.human_source}` : ""}
        {truth.condition ? ` · “${truth.condition}”` : ""}
        {truth.camera != null ? ` · camera ${(truth.camera * 100).toFixed(0)} %` : ""}
      </span>
    </span>
  );
}

export function finite(xs: (number | null)[]): number[] {
  return xs.filter((v): v is number => v != null && Number.isFinite(v));
}

const ok = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

/** True when some value has no neighbour with a value -- bs_w and bs_f, one value every 4 s -- so a line that breaks
 *  at every gap would draw nothing. */
export function sparse(xs: (number | null)[]): boolean {
  return xs.some((v, i) => ok(v) && !ok(xs[i - 1]) && !ok(xs[i + 1]));
}

/** For display only: straight segments between consecutive values (the model sees the gaps as missing). */
export function bridge(xs: (number | null)[]): (number | null)[] {
  const idx = xs.flatMap((v, i) => (ok(v) ? [i] : []));
  const out: (number | null)[] = xs.map(() => null);
  for (let k = 0; k < idx.length; k++) {
    const a = idx[k];
    out[a] = xs[a];
    const b = idx[k + 1];
    if (b == null) break;
    const va = xs[a] as number, vb = xs[b] as number;
    for (let i = a + 1; i < b; i++) out[i] = va + ((vb - va) * (i - a)) / (b - a);
  }
  return out;
}
