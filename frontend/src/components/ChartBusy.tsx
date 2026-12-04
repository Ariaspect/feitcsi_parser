/** A skeleton at a chart's real height while its first data is computed.
 *
 * Reserving the chart's space keeps the page from jumping when the data lands,
 * and the spinner with a word makes the state readable rather than just felt:
 * a blank panel reads as "nothing here".
 */
export function ChartBusy({ height, label = "updating" }: { height: number; label?: string }) {
  return (
    <div
      className="relative w-full animate-pulse rounded-md bg-muted/60"
      style={{ height }}
      role="status"
      aria-label={`${label}…`}
    >
      <Badge label={label} />
    </div>
  );
}

/** Centred spinner with a word, so the state is readable and not just felt. */
function Badge({ label }: { label: string }) {
  return (
    <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
      <span className="flex items-center gap-2 rounded-full bg-background/85 px-2.5 py-1 text-[11px] text-muted-foreground shadow-sm">
        <Spinner />
        {label}…
      </span>
    </div>
  );
}

function Spinner({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`h-3 w-3 animate-spin ${className}`}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="4"
      />
      <path
        className="opacity-90"
        fill="currentColor"
        d="M4 12a8 8 0 0 1 8-8v4a4 4 0 0 0-4 4H4z"
      />
    </svg>
  );
}
