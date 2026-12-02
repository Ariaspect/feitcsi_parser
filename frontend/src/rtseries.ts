// Arithmetic the Realtime tab's client-side history uses. Pure, so it is tested without a server (rtseries.test.ts).
// Not named realtime.ts: on a case-insensitive file system (lg's) the import "./Realtime" resolves to realtime.ts
// before Realtime.tsx.

/** Index of the first value >= v in an ascending array (its length when none). */
export function firstAtOrAfter(xs: number[], v: number): number {
  let lo = 0;
  let hi = xs.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
