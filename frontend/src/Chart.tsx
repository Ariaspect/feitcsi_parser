import { clockTicks, formatClock, formatTime, linePath, linearScale, ticks } from "./series";

/** A line on the chart. `null` values break the line rather than drawing
 *  through the gap -- see `series.linePath`. */
export interface ChartSeries {
  values: (number | null)[];
  color: string;
  width?: number;
  label: string;
  dashed?: boolean;
}

export interface ChartGuide {
  value: number;
  color: string;
  label: string;
}

/** Dots drawn on top of the lines, one per time, each with its own colour --
 *  the values of a channel sampled too sparsely for a line (Physics). */
export interface ChartDots {
  values: (number | null)[];
  colors: string[];
  radius?: number;
  label: string;
}

/** A shaded span behind the lines -- an install minute on the Realtime tab. */
export interface ChartBand {
  t0: number;
  t1: number;
}

export interface ChartProps {
  times: number[];
  domain: [number, number];
  yDomain: [number, number];
  series: ChartSeries[];
  guides?: ChartGuide[];
  bands?: ChartBand[];
  bandColor?: string;
  dots?: ChartDots;
  height?: number;
  yLabel: string;
  /** `"time"`: capture seconds. `"clock"`: the times are epoch seconds,
   *  labelled as local clock time (Realtime). */
  xMode?: "time" | "clock";
  dark: boolean;
  width: number;
}

// Top margin holds the axis label clear of the highest tick label; at 8 the
// two sit on the same line and overprint each other.
export const CHART_MARGIN = { top: 20, right: 12, bottom: 18, left: 44 };

/** The line chart of the Physics and Realtime tabs: lines that break at
 *  missing values, optional dots, dashed guides and shaded bands. */
export function Chart({
  times,
  domain,
  yDomain,
  series,
  guides = [],
  bands = [],
  bandColor = "#d62728",
  dots,
  height = 120,
  yLabel,
  xMode = "time",
  dark,
  width,
}: ChartProps) {
  const inner = {
    w: Math.max(1, width - CHART_MARGIN.left - CHART_MARGIN.right),
    h: Math.max(1, height - CHART_MARGIN.top - CHART_MARGIN.bottom),
  };
  const x = linearScale(domain, [0, inner.w]);
  const y = linearScale(yDomain, [inner.h, 0]);
  const grid = dark ? "#2a2f37" : "#e6e9ee";
  const text = dark ? "#8b95a3" : "#6b7480";
  const span = domain[1] - domain[0];

  return (
    <svg width={width} height={height} role="img" aria-label={yLabel}>
      <g transform={`translate(${CHART_MARGIN.left},${CHART_MARGIN.top})`}>
        {ticks(yDomain[0], yDomain[1], 4).map((v) => (
          <g key={v}>
            <line x1={0} x2={inner.w} y1={y(v)} y2={y(v)} stroke={grid} strokeWidth={1} />
            <text x={-6} y={y(v)} dy="0.32em" textAnchor="end" fontSize={9} fill={text}>
              {v}
            </text>
          </g>
        ))}
        {(xMode === "clock" ? clockTicks(domain[0], domain[1], 6) : ticks(domain[0], domain[1], 6)).map((v) => (
          <text key={v} x={x(v)} y={inner.h + 12} textAnchor="middle" fontSize={9} fill={text}>
            {xMode === "clock" ? formatClock(v, span) : formatTime(v, span)}
          </text>
        ))}
        {bands.map((b, i) => {
          const a = Math.max(0, Math.min(inner.w, x(b.t0)));
          const c = Math.max(0, Math.min(inner.w, x(b.t1)));
          return c > a ? (
            <rect
              key={`band-${i}`}
              x={a}
              width={Math.max(1, c - a)}
              y={0}
              height={inner.h}
              fill={bandColor}
              opacity={0.13}
            />
          ) : null;
        })}
        {guides.map((g) => (
          <line
            key={g.label}
            x1={0}
            x2={inner.w}
            y1={y(g.value)}
            y2={y(g.value)}
            stroke={g.color}
            strokeWidth={1}
            strokeDasharray="4 3"
          />
        ))}
        {series.map((s) => (
          <path
            key={s.label}
            d={linePath(times, s.values, x, y)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.width ?? 1}
            strokeDasharray={s.dashed ? "3 2" : undefined}
            strokeLinejoin="round"
          />
        ))}
        {dots &&
          dots.values.map((v, i) =>
            v === null || !Number.isFinite(v) ? null : (
              <circle
                key={`${dots.label}-${i}`}
                cx={x(times[i])}
                cy={y(v)}
                r={dots.radius ?? 2}
                fill={dots.colors[i]}
              />
            ),
          )}
        <text x={-CHART_MARGIN.left + 2} y={-8} fontSize={9} fill={text}>
          {yLabel}
        </text>
      </g>
    </svg>
  );
}
