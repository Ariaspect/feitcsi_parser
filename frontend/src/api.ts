export interface Meta {
  filename: string;
  chipset: string;
  bandwidth: string | number;
  num_subcarriers: number;
  total_frames: number;
  t_min: number;
  t_max: number;
  num_rx: number;
  num_tx: number;
}

export interface Filters {
  mimo_modes: string[];
  source_macs: string[];
}

export interface CaptureFile {
  filename: string;
  path: string;
  size_bytes: number;
  mtime: number;
  /** Conditions the capture was recorded under, as far as they were recorded.
   *  Absent rather than null when unknown, so "not recorded" is distinguishable
   *  from a recorded blank. `scenario` falls back to what the camera saw
   *  (empty / partial / occupied) when nothing was declared. */
  room?: string;
  configuration?: string;
  scenario?: string;
  subject?: string;
  activity?: string;
  facing?: string;
  distance_m?: number;
  /** Camera-measured occupied fraction, present only with the scenario
   *  fallback above. */
  occupancy?: number;
  /** The operator's ground truth from the capture bar: "occupied" | "empty";
   *  absent when not stated. `presence_source` says who said so. */
  presence?: "occupied" | "empty";
  presence_source?: string;
  /** Fraction of camera frames with a person, whenever a camera sidecar exists. */
  camera_occupancy?: number;
  /** What the capture was taken of, in a few words ("small move + rotating
   *  fan"): the user's GT table, else the scenario typed at capture time.
   *  `recorded_source` says which. */
  recorded?: string;
  recorded_source?: string;
  /** Binary ground truth: the user's GT table, else the operator's presence. */
  gt?: "person" | "empty";
  gt_source?: string;
}

export async function fetchCaptures(signal?: AbortSignal): Promise<CaptureFile[]> {
  const res = await fetch("/api/captures", { signal });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as CaptureFile[];
}

/** The capture to open when none was asked for: the newest one of ordinary
 *  length. The tabs are read on one-minute captures; a multi-hour session
 *  (20261023_132301, 1.7 GB) is newest by mtime but costs minutes and GBs to
 *  open, so "ordinary" is at most twice the listing's median size -- a
 *  one-minute capture is ~11 MB at 43 Hz, and the median follows the rate if
 *  it changes. Falls back to the newest of all. *captures* is newest first. */
export function defaultCapture(captures: CaptureFile[]): CaptureFile {
  const sizes = captures.map((f) => f.size_bytes).sort((a, b) => a - b);
  const median = sizes[Math.floor(sizes.length / 2)] ?? 0;
  return captures.find((f) => f.size_bytes <= 2 * median) ?? captures[0];
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/** Shorten *text* to *max* characters, eliding from the middle.
 *
 * End-truncation is the CSS default and the wrong choice for capture names:
 * these differ in their *tails* (`csi_20260813_030001.dat` vs
 * `csi_20260813_120001.dat`), so cutting the end throws away the only part
 * that identifies the file, extension included. */
export function middleTruncate(text: string, max: number): string {
  if (max <= 1) return text.slice(0, Math.max(0, max));
  if (text.length <= max) return text;
  const keep = max - 1; // one char for the ellipsis
  const head = Math.ceil(keep / 2);
  const tail = keep - head;
  return `${text.slice(0, head)}\u2026${tail > 0 ? text.slice(text.length - tail) : ""}`;
}

/** Fit a capture name into *max* characters, keeping the basename whole.
 *
 * Captures may be nested (`/api/captures` reports a path relative to
 * `captures/`), and the directories are the disposable part — the file itself
 * is what identifies the capture. So the directory prefix is elided first, and
 * only a basename that cannot fit on its own is truncated. */
export function truncateCaptureName(name: string, max: number): string {
  if (name.length <= max) return name;

  const cut = name.lastIndexOf("/");
  if (cut < 0) return middleTruncate(name, max);

  const base = name.slice(cut + 1);
  // "…/" costs 2 characters; below that the directory cannot be shown at all.
  if (base.length + 2 >= max) return middleTruncate(base, max);
  return `${middleTruncate(name.slice(0, cut), max - base.length - 1)}/${base}`;
}

function filterParams(mimo?: string | null, sourceMac?: string | null): string {
  let p = "";
  if (mimo && mimo !== "all") p += `&mimo=${encodeURIComponent(mimo)}`;
  if (sourceMac && sourceMac !== "all") p += `&source_mac=${encodeURIComponent(sourceMac)}`;
  return p;
}

export async function fetchMeta(
  path: string,
  signal?: AbortSignal,
  mimo?: string | null,
  sourceMac?: string | null,
): Promise<Meta> {
  const url = `/api/meta?path=${encodeURIComponent(path)}${filterParams(mimo, sourceMac)}`;
  const res = await fetch(url, { signal });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as Meta;
}

export async function fetchFilters(
  path: string,
  signal?: AbortSignal,
): Promise<Filters> {
  const url = `/api/filters?path=${encodeURIComponent(path)}`;
  const res = await fetch(url, { signal });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as Filters;
}

export interface Tile {
  grid: Float32Array; // length = height * width, row-major, row 0 = highest subcarrier
  width: number;
  height: number;
  /** The window THIS tile covers. Columns are quantised to a fixed lattice,
   *  so the backend snaps the requested window outwards and reports what it
   *  actually served -- always containing the request, never equal to it by
   *  luck. Draw against these, not against what was asked for: assuming the
   *  request came back verbatim shifts the image by up to one column and
   *  brings back the crawling the lattice removed. */
  t0: number;
  t1: number;
  /** Seconds per column, and the lattice level it came from. A pan or a live
   *  poll at the same level keeps every column it already had. */
  dt: number;
  level: number;
  captureTMin: number;
  captureTMax: number; // the whole capture's extent, NOT this tile's window
  framesDecoded: number;
  totalInRange: number;
  exact: boolean;
  /** False when a correction metric had no absolute orientation to anchor
   *  to, so this tile's polarity is not comparable with another view's. */
  anchored: boolean;
  /** True when the receiver's per-gain-state amplitude distortion was removed
   *  from this tile. False means the values are exactly as decoded: the
   *  toggle is off, the metric is one the correction does not touch, the
   *  capture is not MediaTek, or its gain never stepped. */
  agcCorrected: boolean;
  /** How many gain states carried a correction. 0 when agcCorrected is false. */
  agcStates: number;
  vmin: number;
  vmax: number;
  pLow: number; // 1st percentile of finite values — robust scale for amplitude
  pHigh: number; // 99th percentile — amplitude locks to this, not vmin/vmax
}

export type Metric =
  | "amplitude"
  | "phase"
  | "csi_ratio_amplitude"
  | "csi_ratio_phase"
  // Derived phase views. Unwrapped values are no longer angles on a circle,
  // so they take a sequential palette and an auto-fitted scale, not TWILIGHT
  // and a fixed [-pi, pi].
  | "phase_unwrapped"
  | "phase_detrended"
  | "csi_ratio_phase_unwrapped"
  // Swap-corrected ratio: same units and ranges as the uncorrected pair,
  // with frames whose rx streams arrived exchanged put back the right way up.
  | "csi_ratio_phase_corrected"
  | "csi_ratio_amplitude_corrected"
  // Unwrapped along time on the corrected ratio: accumulated phase, so it
  // leaves [-pi, pi] and takes a fitted scale like the amplitude metrics.
  | "csi_ratio_phase_time_unwrapped"
  // The vendored parser's own planes, produced by its functions rather than
  // derived from ours: RSSI-restored absolute amplitude, and the phase and
  // magnitude of its conjugate-across-rx feature. Bins its occupancy rule
  // rejects arrive as NaN, so they render blank rather than as measurements.
  | "lg_amplitude"
  | "lg_conj_phase"
  | "lg_conj_amplitude"
  // Delay-domain view of the raw channel (rx0/tx0), not the ratio:
  // abs(IFFT(amplitude, phase)) per frame. Row 0 is not a subcarrier here,
  // it is a delay tap, fftshifted onto the same centred axis the other
  // panels use -- but unlike the ratio's own CIR, the peak is not
  // zero-referenced (no CFO/SFO cancellation for a single channel), so it
  // sits off-centre by this capture's own uncalibrated timing offset.
  | "csi_cir";

export async function fetchTile(
  path: string,
  t0: number,
  t1: number,
  width: number,
  metric: Metric,
  signal?: AbortSignal,
  mimo?: string | null,
  sourceMac?: string | null,
  interpolate?: boolean,
  agc?: boolean,
): Promise<Tile> {
  const url =
    `/api/tile?path=${encodeURIComponent(path)}` +
    `&t0=${t0}&t1=${t1}&width=${width}&metric=${metric}` +
    filterParams(mimo, sourceMac) +
    // Omit when true: that is the backend's own default, and every existing
    // caller that never heard of this parameter must keep building the same
    // URL it always has.
    (interpolate === false ? "&interpolate=false" : "") +
    (agc === false ? "&agc=false" : "");
  const res = await fetch(url, { signal });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  // The backend writes little-endian float32 explicitly (grid.astype("<f4")).
  // Every platform this runs on is little-endian, so a direct Float32Array view
  // over the ArrayBuffer is correct without a byte-swap.
  const grid = new Float32Array(await res.arrayBuffer());
  const h = res.headers;
  return {
    grid,
    width: parseInt(h.get("X-Tile-Width") ?? "0", 10),
    height: parseInt(h.get("X-Tile-Height") ?? "0", 10),
    // Fall back to the requested window for a backend older than the
    // lattice, which served exactly what it was asked for.
    t0: parseFloat(h.get("X-Tile-T0") ?? String(t0)),
    t1: parseFloat(h.get("X-Tile-T1") ?? String(t1)),
    dt: parseFloat(h.get("X-Tile-DT") ?? "0"),
    level: parseInt(h.get("X-Tile-Level") ?? "0", 10),
    captureTMin: parseFloat(h.get("X-Capture-TMin") ?? "0"),
    captureTMax: parseFloat(h.get("X-Capture-TMax") ?? "0"),
    framesDecoded: parseInt(h.get("X-Tile-Frames") ?? "0", 10),
    totalInRange: parseInt(h.get("X-Tile-Total") ?? "0", 10),
    exact: h.get("X-Tile-Exact") === "1",
    // Absent header means an older backend that always anchored implicitly.
    anchored: h.get("X-Tile-Anchored") !== "0",
    // Absent header means a backend older than the correction, which never
    // applied one -- so "not corrected" is the honest reading, not "unknown".
    agcCorrected: h.get("X-Tile-Agc") === "1",
    agcStates: parseInt(h.get("X-Tile-AgcStates") ?? "0", 10),
    vmin: parseFloat(h.get("X-Tile-VMin") ?? "0"),
    vmax: parseFloat(h.get("X-Tile-VMax") ?? "0"),
    pLow: parseFloat(h.get("X-Tile-PLow") ?? "0"),
    pHigh: parseFloat(h.get("X-Tile-PHigh") ?? "0"),
  };
}

/** Metrics /api/doppler accepts. `csi_ratio_complex` is the complex ratio
 *  itself and is the one to read a room from: it is the only one whose
 *  Doppler is *signed*, and it never unwraps anything. The other two are real
 *  series, so their spectra are conjugate-symmetric and approaching motion
 *  lands on the same row as receding. Raw wrapped phase is deliberately
 *  absent — its 2π jumps are broadband steps that read as motion that is not
 *  there. */
export type DopplerMetric =
  | "csi_ratio_complex"
  | "amplitude"
  | "csi_ratio_phase_time_unwrapped";

export interface DopplerTile extends Tile {
  /** The capture's own median frame rate over the frames in range — not a
   *  function of any requested width. */
  fs: number;
  /** Bottom of the frequency axis. 0 for the real metrics, whose spectra are
   *  conjugate-symmetric — approaching and receding motion land on the same
   *  row there. About -fs/2 for `csi_ratio_complex`, where the sign survives
   *  and the two directions are separate rows. */
  fMin: number;
  /** Top of the frequency axis, Nyquist. Motion above it aliases: at 5 GHz a
   *  1 m/s movement sits near 33 Hz, far above any capture here. */
  fMax: number;
  win: number;
  hop: number;
  winSeconds: number;
  /** The fixed colour range this panel should use, in dB. Doppler values are
   *  normalised by the taper's coherent gain and served in dB, so the same
   *  number means the same motion in every capture. Auto-fitting instead is
   *  what made two captures of the same room look different: one spanning
   *  0..0.2 in raw magnitude and another 0..7.0, both stretched across the
   *  whole ramp. */
  scaleMin: number;
  scaleMax: number;
}

export async function fetchDoppler(
  path: string,
  t0: number,
  t1: number,
  metric: DopplerMetric,
  winSeconds: number,
  signal?: AbortSignal,
  mimo?: string | null,
  sourceMac?: string | null,
  interpolate?: boolean,
): Promise<DopplerTile> {
  const url =
    `/api/doppler?path=${encodeURIComponent(path)}` +
    `&t0=${t0}&t1=${t1}&metric=${metric}&win_seconds=${winSeconds}` +
    filterParams(mimo, sourceMac) +
    (interpolate === false ? "&interpolate=false" : "");
  const res = await fetch(url, { signal });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  const grid = new Float32Array(await res.arrayBuffer());
  const h = res.headers;
  return {
    grid,
    width: parseInt(h.get("X-Doppler-Width") ?? "0", 10),
    height: parseInt(h.get("X-Doppler-Height") ?? "0", 10),
    // Column centres, not the requested range: a column is centred on its
    // window, so the first sits half a window inside t0. Labelling the axis
    // from the request would draw every column half a window too early.
    t0: parseFloat(h.get("X-Doppler-ColT0") ?? "0"),
    t1: parseFloat(h.get("X-Doppler-ColT1") ?? "0"),
    // Doppler columns are STFT windows, laid out by the hop the backend
    // chose, not by the tile lattice — so there is no level to report and dt
    // is read off the columns themselves.
    dt: 0,
    level: 0,
    captureTMin: parseFloat(h.get("X-Capture-TMin") ?? "0"),
    captureTMax: parseFloat(h.get("X-Capture-TMax") ?? "0"),
    framesDecoded: parseInt(h.get("X-Doppler-Frames") ?? "0", 10),
    totalInRange: parseInt(h.get("X-Doppler-Frames") ?? "0", 10),
    // Columns are windows, never stride-sampled frames, so there is no
    // inexact case to report and nothing to anchor against another view.
    exact: true,
    anchored: true,
    scaleMin: parseFloat(h.get("X-Doppler-ScaleMin") ?? "-55"),
    scaleMax: parseFloat(h.get("X-Doppler-ScaleMax") ?? "-15"),
    // The Doppler path runs on the CSI ratio, which divides the gain out.
    agcCorrected: false,
    agcStates: 0,
    vmin: parseFloat(h.get("X-Tile-VMin") ?? "0"),
    vmax: parseFloat(h.get("X-Tile-VMax") ?? "0"),
    pLow: parseFloat(h.get("X-Tile-PLow") ?? "0"),
    pHigh: parseFloat(h.get("X-Tile-PHigh") ?? "0"),
    fs: parseFloat(h.get("X-Doppler-Fs") ?? "0"),
    fMin: parseFloat(h.get("X-Doppler-FMin") ?? "0"),
    fMax: parseFloat(h.get("X-Doppler-FMax") ?? "0"),
    win: parseInt(h.get("X-Doppler-Win") ?? "0", 10),
    hop: parseInt(h.get("X-Doppler-Hop") ?? "0", 10),
    winSeconds: parseFloat(h.get("X-Doppler-WinSeconds") ?? "0"),
  };
}

/** Ground truth recorded beside a capture by the labelled-run wrapper. */
export interface LabelPresence {
  timeS: number[];
  present: boolean[];
  maxConf: number[];
  roi: number[] | null;
  model: string | null;
}

export interface LabelPhase {
  label: string;
  t0: number;
  t1: number;
}

export interface Labels {
  /** Per-frame webcam detections, or null when no `_cv.json` sits beside the
   *  capture. Times are relative to the capture's first sample. */
  present: LabelPresence | null;
  /** The run's INTENDED protocol, not observed truth — measured transitions
   *  have run 2-18 s late. Where the two disagree, `present` is the evidence. */
  phases: LabelPhase[] | null;
  position?: string | null;
  source: string | null;
  captureStartUtcEpoch: number | null;
}

export async function fetchLabels(
  path: string,
  signal?: AbortSignal,
): Promise<Labels> {
  const url = `/api/labels?path=${encodeURIComponent(path)}`;
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`labels: ${res.status}`);
  return res.json();
}

// ---------------------------------------------------------------------------
// Capture control: start / stop / batch the one-minute captures from the web.

export interface CapturePreflight {
  checked_at: number | null;
  board_reachable: boolean | null;
  link: "wired" | "wifi" | "none" | null;   // what a capture started now would use
  link_detail: string | null;
  board_address: string | null;
  webcam_busy: boolean | null;
  webcam_holder: string | null;
  remote_reachable: boolean | null;
  disk_free_mb: number | null;
  capture_lock_busy: boolean | null;
  checking: boolean;
}

export interface CaptureRun {
  index: number;
  started_at: number;
  pid: number | null;
  stamp: string | null;
  capture_started_at: number | null;
  ended_at: number | null;
  rc: number | null;
  /** running | done | failed | skipped | aborted | cancelled | hung */
  outcome: string;
  summary: string;
  sidecar: string | null;
}

export interface CaptureJob {
  duration_s: number;
  delay_s: number;
  count: number;
  gap_s: number;
  room: string | null;
  scenario: string | null;
  note: string | null;
  upload: boolean;
  label: boolean;
  presence: string | null;
  created_at: number;
}

export interface CaptureStatus {
  /** idle | countdown | starting | waking | running | finishing | between | stopping */
  state: string;
  busy: boolean;
  job: CaptureJob | null;
  runs: CaptureRun[];
  current: (CaptureRun & { elapsed_s: number; duration_s: number | null }) | null;
  countdown_remaining_s: number | null;
  error: string | null;
  preflight: CapturePreflight;
  log: string[];
  script: string;
  capture_dir: string;
  board: string | null;
  remote: string | null;
  limits: Record<string, [number, number]>;
  /** the board's stimulus ping interval, fixed server-side (0.02 s, about 43 Hz of CSI) */
  ping_interval: number;
  /** machine that runs the capture script */
  host: string;
  /** present when this server forwarded the request to the capture laptop */
  proxied_via?: string;
  proxy_host?: string;
  /** catch-up upload of captures recorded while lg was unreachable */
  sync?: { running: boolean; last_at: number | null; last_result: string | null; pending: number | null; error: string | null };
}

export interface CaptureStartRequest {
  duration_s: number;
  delay_s: number;
  count: number;
  gap_s: number;
  room?: string;
  scenario?: string;
  note?: string;
  upload: boolean;
  label: boolean;
  /** operator's ground truth when there is no webcam: "occupied" | "empty"; omitted = not stated */
  presence?: "occupied" | "empty";
}

async function captureError(res: Response, what: string): Promise<Error> {
  let detail = "";
  try {
    const body = await res.json();
    detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body);
  } catch {
    detail = await res.text().catch(() => "");
  }
  return new Error(`${what} failed (${res.status}): ${detail}`);
}

export async function fetchCaptureStatus(signal?: AbortSignal): Promise<CaptureStatus> {
  const res = await fetch("/api/capture/status", { signal });
  if (!res.ok) throw await captureError(res, "capture status");
  return (await res.json()) as CaptureStatus;
}

export async function startCapture(req: CaptureStartRequest): Promise<CaptureStatus> {
  const res = await fetch("/api/capture/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw await captureError(res, "capture start");
  return (await res.json()) as CaptureStatus;
}

export async function stopCapture(): Promise<CaptureStatus> {
  const res = await fetch("/api/capture/stop", { method: "POST" });
  if (!res.ok) throw await captureError(res, "capture stop");
  return (await res.json()) as CaptureStatus;
}

/** The conditions of one capture read fresh from its sidecars (presence, camera_occupancy, scenario ...):
 *  the listing is fetched once per page load and would miss a sidecar written after a capture ended. */
export async function fetchCaptureConditions(path: string, signal?: AbortSignal): Promise<Partial<CaptureFile>> {
  const res = await fetch(`/api/capture_conditions?path=${encodeURIComponent(path)}`, { signal });
  if (!res.ok) throw await captureError(res, "capture conditions");
  return (await res.json()) as Partial<CaptureFile>;
}

export async function syncCaptures(): Promise<CaptureStatus> {
  const res = await fetch("/api/capture/sync", { method: "POST" });
  if (!res.ok) throw await captureError(res, "capture sync");
  return (await res.json()) as CaptureStatus;
}

/** Room of a capture as the per-room models see it: which fold judges it and whose empties calibrate it. */
export interface RoomFold {
  room: string;
  fold: string;
  calibrated_with: string;
  source: string;
}

export interface ModelTruth {
  human: string | null;
  human_source: string | null;
  condition: string | null;
  camera: number | null;
}

/** One model's verdict on a window of the Physics tab. */
export interface PhysVerdict {
  p: number;
  label: number;
  p_seeds: (number | null)[];
  trained_on: string[];
}

/** The rule of the final model (backend tfm_deck.json); null when the server runs TFM_PHYS_MODELS=legacy. */
export interface FinalModel {
  model: string;
  seed: number;
  training: { window_tokens: number; crop: number | null; epochs: number; swa_epochs: [number, number]; seed_rule: string; min_rate_hz: number; script: string };
  verdict: { rule: string; threshold: number; min_rate_hz: number };
}

/** Accuracy (%) of one set, overall and by KPI; ``ba`` (balanced accuracy) on the pooled row only. */
export interface PhysAcc {
  n: number;
  all: number | null;
  kpi1: number | null;
  kpi2: number | null;
  ba?: number | null;
}

/** One stage of the board / lg timing: median seconds per one-minute window. */
export interface PhysTimingRow {
  stem: string;
  room: string | null;
  w: number | null;
  p: Record<string, number>;
  t: Record<string, number>;
}

export interface PhysTiming {
  machine: string;
  note: string;
  reps: number;
  stages: string[];
  rows: PhysTimingRow[];
  median: Record<string, number>;
  max: Record<string, number>;
  p_match?: string | null;
}

/** Display-only results of the Physics tab (backend/tfm_phys_results.json). */
export interface PhysResults {
  generated?: string;
  verification?: {
    windows: number;
    computed: number;
    n_errors: number;
    wall_s: number;
    tab_room_lookup_ok: number;
    references_n: number;
    sets_n: Record<string, number>;
    channels: Record<string, { max_rel_diff: Record<string, number>; nan_mismatch: Record<string, number> }>;
    probabilities: Record<string, { n: number; max_abs_diff: number; verdict_flips: number }>;
    accuracy: Record<string, Record<string, Record<string, PhysAcc>>>;
    strata_loeo: Record<string, Record<string, number | null>>;
    conditions: { set: string; room: string; cond: string; n: number; y: number; obj: number; [k: string]: string | number }[];
  };
  board?: PhysTiming;
  lg?: PhysTiming;
  /** The final model's checks (scripts/verify_deck_model.py, the board bench), merged by scripts/tfm_phys_results.py. */
  final?: PhysFinal;
}

export interface PhysFinalCheck {
  n: number;
  max_abs_dp: number;
  verdict_flips: number;
  min_rate_hz: number;
  rate_ok: boolean;
}

export interface PhysFinal {
  verify?: {
    windows: number;
    environment_rows: PhysFinalCheck;
    day1_windows: PhysFinalCheck;
    accuracy: Record<string, { kpi1: number | null; kpi2: number | null; all: number | null; n: number }>;
  };
  board?: { machine: string; note: string; total_s: number; forward_ms: number; total_30s_s: number };
}

/** /api/tfm-phys: the Physics tab -- seq13pw / seq15pwu (and the 17-channel base, same calibration) on one window
 *  (backend/tfm_phys.py). */
export interface TfmPhys {
  file: string;
  window: number;
  windows: [number, number][];
  window_s: [number, number];
  channels: string[];
  models: Record<string, { variant: string; channels: string[]; log_channels: string[]; calibrated_channels: string[] }>;
  raw: (number | null)[][];
  calibrated: (number | null)[][] | null;
  swing_period_s: number | null;
  swing_a: number | null;
  swing_ab: number | null;
  w: number | null;
  room: RoomFold | null;
  reference_minute: boolean;
  /** The window's CSI rate; the final model was trained on windows of at least min_rate_hz only. */
  rate_hz: number | null;
  rate_ok: boolean;
  min_rate_hz: number;
  verdicts: Record<string, PhysVerdict>;
  threshold: number;
  final_model?: FinalModel | null;
  timings: Record<string, number | null>;
  results: PhysResults;
  truth: ModelTruth;
}

export async function fetchTfmPhys(path: string, window: number, signal?: AbortSignal): Promise<TfmPhys> {
  const res = await fetch(`/api/tfm-phys?path=${encodeURIComponent(path)}&window=${window}`, { signal });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `physics: ${res.status}`);
  }
  return res.json();
}

/** One row of the threshold-per-rate measurement (backend/realtime.py RATE_TABLE, offline 2026-11-02). */
export interface RealtimeRateRow {
  rate_hz: number;
  window_s: number;
  lag_s: number;
  threshold: number;
  empty_alarms_per_h: number;
  big: number;
  small: number;
  still: number;
  static_fan: number;
  robot: number;
  entries: string;
  onset_s: number;
}

/** last / min / mean / p50 / p95 / max / n of one computation-time series (backend/realtime.py _stats). */
export interface RealtimeStat {
  last: number;
  min: number;
  mean: number;
  p50: number;
  p95: number;
  max: number;
  n: number;
}

/** Computation time over the last `window_s` on the host that runs the channel (the laptop). */
export interface RealtimeTiming {
  host: string;
  window_s: number;
  batches: number;
  per_frame_us: RealtimeStat | null;
  decode_per_frame_us: RealtimeStat | null;
  steps_per_frame_us: RealtimeStat | null;
  per_value_us: RealtimeStat | null;
  batch_ms: RealtimeStat | null;
  frames_per_batch: RealtimeStat | null;
  latency_s: RealtimeStat | null;
  cpu_percent: number | null;
}

/** What the alarm is judged on and what it separates ([what, measured]), from the 2026-11-02 measurement. */
export interface RealtimeMetric {
  name: string;
  family: string[];
  separates: [string, string][];
  does_not: [string, string][];
}

/** One 5-s judgment of the last minute (backend/realtime_presence.py); P per model key, absent before a reference. */
export interface PresenceRow {
  t: number;
  first_stamp: number;
  frames: number;
  span_s: number;
  compute_s: number;
  install_minute?: number;
  reference_saved?: boolean;
  [model: string]: number | boolean | undefined;
}

/** The 13F / 15F judgments every 5 s on the Realtime stream, and their install reference. */
export interface RealtimePresence {
  models: { key: string; label: string }[];
  fold: string;
  trained_on: string[];
  threshold: number;
  hop_s: number;
  window_s: number;
  install_minutes: number;
  reference: { minutes: number; first_wall: number[]; saved: number; path: string } | null;
  installing: boolean;
  install_done: number;
  detail: string;
  errors: number;
  ring_mb: number;
  compute_s: { p50: number; max: number; n: number } | null;
  rows: PresenceRow[];
}

/** GET /api/realtime/status: the real-time movement channel (backend/realtime.py). Times are epoch seconds. */
export interface RealtimeStatus {
  enabled: boolean;
  state: "stopped" | "waiting" | "starting" | "streaming" | "capture" | "error";
  detail: string;
  source: "stream" | "capture" | null;
  source_file: string | null;
  board: string | null;
  now: number;
  started_at: number | null;
  threshold: number;
  default_threshold: number;
  ping_interval_s: number;
  sampling_rate_hz: number | null;
  frames: number;
  signal: { lag_s: number; window_s: number; hop_s: number; refractory_s: number };
  rate_table: RealtimeRateRow[];
  metric: RealtimeMetric;
  timing: RealtimeTiming;
  /** the self ratio every hop; `src` 0 = own stream, 1 = a running capture's file */
  t: number[];
  x: (number | null)[];
  src: number[];
  /** frames the signal used per wall-clock second */
  rate_t: number[];
  rate: number[];
  alarms: { t: number; x: number }[];
  presence?: RealtimePresence;
  log: string[];
  proxied_via?: string;
}

async function realtimeCall(url: string, what: string, init?: RequestInit): Promise<RealtimeStatus> {
  const res = await fetch(url, init);
  if (!res.ok) throw await captureError(res, what);
  return (await res.json()) as RealtimeStatus;
}

export function fetchRealtimeStatus(
  since: number,
  windowS: number,
  signal?: AbortSignal,
  psince = 0,
): Promise<RealtimeStatus> {
  return realtimeCall(`/api/realtime/status?since=${since}&window_s=${windowS}&psince=${psince}`, "realtime status", {
    signal,
  });
}

export function installRealtimeReference(): Promise<RealtimeStatus> {
  return realtimeCall("/api/realtime/install", "realtime install", { method: "POST" });
}

export function cancelRealtimeInstall(): Promise<RealtimeStatus> {
  return realtimeCall("/api/realtime/install/cancel", "realtime install cancel", { method: "POST" });
}

export function startRealtime(): Promise<RealtimeStatus> {
  return realtimeCall("/api/realtime/start", "realtime start", { method: "POST" });
}

export function stopRealtime(): Promise<RealtimeStatus> {
  return realtimeCall("/api/realtime/stop", "realtime stop", { method: "POST" });
}

export function setRealtimeThreshold(threshold: number): Promise<RealtimeStatus> {
  return realtimeCall("/api/realtime/threshold", "realtime threshold", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold }),
  });
}
