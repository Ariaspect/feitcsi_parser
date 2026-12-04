import { describe, it, expect, vi, afterEach } from "vitest";
import { defaultCapture, fetchDoppler, fetchMeta, fetchTile, truncateCaptureName } from "./api";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function mockResponse(opts: {
  ok?: boolean;
  status?: number;
  body?: ArrayBuffer;
  json?: unknown;
  headers?: Record<string, string>;
}) {
  const ok = opts.ok ?? true;
  const headers = opts.headers ?? {};
  return {
    ok,
    status: opts.status ?? (ok ? 200 : 500),
    arrayBuffer: () => Promise.resolve(opts.body ?? new ArrayBuffer(0)),
    text: () => Promise.resolve("error body"),
    json: () => Promise.resolve(opts.json ?? {}),
    headers: {
      get: (name: string) => headers[name] ?? null,
    },
  };
}

describe("fetchMeta", () => {
  it("parses the JSON response into a Meta object", async () => {
    const mockMeta = {
      filename: "capture.bin",
      chipset: "MediaTek",
      bandwidth: 80,
      num_subcarriers: 242,
      total_frames: 1000,
      t_min: 0.0,
      t_max: 10.5,
      num_rx: 1,
      num_tx: 1,
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ json: mockMeta })));

    const meta = await fetchMeta("captures/capture.bin");
    expect(meta).toEqual(mockMeta);
    expect(meta.filename).toBe("capture.bin");
    expect(meta.num_subcarriers).toBe(242);
    expect(meta.t_max).toBe(10.5);
  });

  it("encodes the path in the URL", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ json: {} })));
    await fetchMeta("captures/my file.bin");
    expect(fetch).toHaveBeenCalledTimes(1);
    const url = (fetch as ReturnType<typeof vi.fn>).mock.calls[0][0] as string;
    expect(url).toContain("path=captures%2Fmy%20file.bin");
  });

  it("passes the signal through to fetch", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ json: {} })));
    const controller = new AbortController();
    await fetchMeta("p", controller.signal);
    const init = (fetch as ReturnType<typeof vi.fn>).mock.calls[0][1] as RequestInit;
    expect(init.signal).toBe(controller.signal);
  });

  it("throws on HTTP error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(mockResponse({ ok: false, status: 404 })),
    );
    await expect(fetchMeta("p")).rejects.toThrow("HTTP 404");
  });
});

describe("fetchTile", () => {
  function float32Buf(values: number[]): ArrayBuffer {
    const buf = new ArrayBuffer(values.length * 4);
    new Float32Array(buf).set(values);
    return buf;
  }

  it("decodes the float32 body and parses all headers including exact and capture extent", async () => {
    const body = float32Buf([1.0, 2.0, NaN, -Infinity]);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body,
          headers: {
            "X-Tile-Width": "2",
            "X-Tile-Height": "2",
            "X-Capture-TMin": "0.0",
            "X-Capture-TMax": "10.5",
            "X-Tile-Frames": "100",
            "X-Tile-Total": "200",
            "X-Tile-Exact": "0",
            "X-Tile-VMin": "-90.5",
            "X-Tile-VMax": "-30.2",
            "X-Tile-PLow": "-55.0",
            "X-Tile-PHigh": "-35.0",
          },
        }),
      ),
    );

    const tile = await fetchTile("captures/capture.bin", 0, 10, 2, "amplitude");

    expect(tile.width).toBe(2);
    expect(tile.height).toBe(2);
    expect(tile.t0).toBe(0);
    expect(tile.t1).toBe(10);
    // X-Capture-TMin/TMax are the WHOLE capture's extent, not this tile's.
    expect(tile.captureTMin).toBe(0.0);
    expect(tile.captureTMax).toBe(10.5);
    expect(tile.framesDecoded).toBe(100);
    expect(tile.totalInRange).toBe(200);
    expect(tile.exact).toBe(false);
    expect(tile.vmin).toBe(-90.5);
    expect(tile.vmax).toBe(-30.2);
    expect(tile.pLow).toBe(-55.0);
    expect(tile.pHigh).toBe(-35.0);

    // Body decode: little-endian float32, row-major.
    expect(tile.grid.length).toBe(4);
    expect(tile.grid[0]).toBeCloseTo(1.0);
    expect(tile.grid[1]).toBeCloseTo(2.0);
    expect(Number.isNaN(tile.grid[2])).toBe(true);
    expect(tile.grid[3]).toBe(-Infinity);
  });

  it("exact=true when X-Tile-Exact is '1'", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0]),
          headers: {
            "X-Tile-Width": "1",
            "X-Tile-Height": "1",
            "X-Tile-Exact": "1",
          },
        }),
      ),
    );
    const tile = await fetchTile("p", 0, 1, 1, "amplitude");
    expect(tile.exact).toBe(true);
  });

  it("builds the URL with path, t0, t1, width, and metric", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0]),
          headers: { "X-Tile-Width": "1", "X-Tile-Height": "1", "X-Tile-Exact": "1" },
        }),
      ),
    );
    await fetchTile("captures/cap.bin", 1.5, 9.75, 800, "phase");
    const url = (fetch as ReturnType<typeof vi.fn>).mock.calls[0][0] as string;
    expect(url).toContain("path=captures%2Fcap.bin");
    expect(url).toContain("t0=1.5");
    expect(url).toContain("t1=9.75");
    expect(url).toContain("width=800");
    expect(url).toContain("metric=phase");
  });

  // Columns are quantised to a lattice, so the backend snaps the window
  // outwards and reports what it served. Drawing against the requested window
  // instead shifts the image by up to one column, which is the crawling the
  // lattice exists to remove.
  it("takes the tile's window from the headers, not from the request", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0, 2.0]),
          headers: {
            "X-Tile-Width": "2",
            "X-Tile-Height": "1",
            "X-Tile-T0": "1.024",
            "X-Tile-T1": "3.072",
            "X-Tile-DT": "1.024",
            "X-Tile-Level": "10",
          },
        }),
      ),
    );
    const tile = await fetchTile("p", 1.5, 2.5, 2, "amplitude");
    expect(tile.t0).toBe(1.024);
    expect(tile.t1).toBe(3.072);
    expect(tile.dt).toBe(1.024);
    expect(tile.level).toBe(10);
  });

  it("falls back to the requested window when the backend reports none", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0]),
          headers: { "X-Tile-Width": "1", "X-Tile-Height": "1" },
        }),
      ),
    );
    const tile = await fetchTile("p", 4, 9, 1, "amplitude");
    expect(tile.t0).toBe(4);
    expect(tile.t1).toBe(9);
  });

  it("passes the signal through to fetch", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0]),
          headers: { "X-Tile-Width": "1", "X-Tile-Height": "1", "X-Tile-Exact": "1" },
        }),
      ),
    );
    const controller = new AbortController();
    await fetchTile("p", 0, 1, 1, "amplitude", controller.signal);
    const init = (fetch as ReturnType<typeof vi.fn>).mock.calls[0][1] as RequestInit;
    expect(init.signal).toBe(controller.signal);
  });

  it("omits interpolate from the URL when true or unset, matching the backend's own default", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0]),
          headers: { "X-Tile-Width": "1", "X-Tile-Height": "1", "X-Tile-Exact": "1" },
        }),
      ),
    );
    await fetchTile("p", 0, 1, 1, "amplitude", undefined, null, null, true);
    await fetchTile("p", 0, 1, 1, "amplitude");
    const calls = (fetch as ReturnType<typeof vi.fn>).mock.calls;
    expect(calls[0][0] as string).not.toContain("interpolate");
    expect(calls[1][0] as string).not.toContain("interpolate");
  });

  it("adds interpolate=false to the URL when explicitly disabled", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({
          body: float32Buf([1.0]),
          headers: { "X-Tile-Width": "1", "X-Tile-Height": "1", "X-Tile-Exact": "1" },
        }),
      ),
    );
    await fetchTile("p", 0, 1, 1, "amplitude", undefined, null, null, false);
    const url = (fetch as ReturnType<typeof vi.fn>).mock.calls[0][0] as string;
    expect(url).toContain("interpolate=false");
  });

  it("throws on HTTP error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(mockResponse({ ok: false, status: 500 })),
    );
    await expect(fetchTile("p", 0, 1, 1, "amplitude")).rejects.toThrow("HTTP 500");
  });
});

describe("fetchDoppler", () => {
  function dopplerResponse(width: number, height: number, fMin = "0") {
    const grid = new Float32Array(width * height).fill(1);
    return new Response(grid.buffer, {
      status: 200,
      headers: {
        "X-Doppler-Width": String(width),
        "X-Doppler-Height": String(height),
        "X-Doppler-Fs": "17.86",
        "X-Doppler-FMin": fMin,
        "X-Doppler-FMax": "8.93",
        "X-Doppler-Win": String((height - 1) * 2),
        "X-Doppler-Hop": String(height - 1),
        "X-Doppler-WinSeconds": "30",
        "X-Doppler-Frames": "5524",
        "X-Doppler-ColT0": "15",
        "X-Doppler-ColT1": "185",
        "X-Capture-TMin": "0",
        "X-Capture-TMax": "200",
        "X-Tile-VMin": "0",
        "X-Tile-VMax": "10",
        "X-Tile-PLow": "1",
        "X-Tile-PHigh": "9",
      },
    });
  }

  afterEach(() => vi.unstubAllGlobals());

  it("parses the grid and the doppler headers", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => dopplerResponse(20, 129)));
    const tile = await fetchDoppler("c.bin", 0, 200, "csi_ratio_phase_time_unwrapped", 30);
    expect(tile.width).toBe(20);
    expect(tile.height).toBe(129);
    expect(tile.grid.length).toBe(20 * 129);
    expect(tile.fs).toBeCloseTo(17.86);
    expect(tile.fMin).toBe(0);
    expect(tile.fMax).toBeCloseTo(8.93);
    // Column centres, not the requested range.
    expect(tile.t0).toBeCloseTo(15);
    expect(tile.t1).toBeCloseTo(185);
  });

  it("sends win_seconds and the filter params", async () => {
    const spy = vi.fn(async (_url: string) => dopplerResponse(4, 5));
    vi.stubGlobal("fetch", spy);
    await fetchDoppler("c.bin", 1, 2, "csi_ratio_phase_time_unwrapped", 45, undefined, "2x2", "aa:bb");
    const url = String(spy.mock.calls[0][0]);
    expect(url).toContain("/api/doppler?");
    expect(url).toContain("win_seconds=45");
    expect(url).toContain("mimo=2x2");
  });

  it("reads a two-sided axis from the complex metric", async () => {
    // The signed axis is the whole reason this metric exists: a panel that
    // read fMin as 0 would label receding motion as approaching.
    vi.stubGlobal("fetch", vi.fn(async () => dopplerResponse(20, 258, "-8.93")));
    const tile = await fetchDoppler("c.bin", 0, 200, "csi_ratio_complex", 30);
    expect(tile.fMin).toBeCloseTo(-8.93);
    expect(tile.fMax).toBeCloseTo(8.93);
  });

  it("throws with the server status on an error", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("too short", { status: 400 })));
    await expect(fetchDoppler("c.bin", 0, 1, "csi_ratio_phase_time_unwrapped", 600)).rejects.toThrow(/400/);
  });
});

describe("truncateCaptureName", () => {
  it("leaves a name that fits alone", () => {
    expect(truncateCaptureName("capture.bin", 30)).toBe("capture.bin");
    expect(truncateCaptureName("csi_20260813_030001.bin", 23)).toBe("csi_20260813_030001.bin");
  });

  it("elides the middle and keeps the tail", () => {
    const out = truncateCaptureName("csi_20260813_030001.bin", 16);
    expect(out).toHaveLength(16);
    expect(out.startsWith("csi_")).toBe(true);
    expect(out.endsWith(".bin")).toBe(true);
    expect(out).toContain("…");
  });

  it("keeps sibling captures distinct at the width the toolbar uses", () => {
    // These differ only in their tails, which is exactly what end-truncation
    // throws away. Middle truncation keeps them apart -- provided the tail it
    // keeps reaches the differing characters, which it does at the real width.
    const a = truncateCaptureName("csi_20260813_030001.bin", 30);
    const b = truncateCaptureName("csi_20260813_120001.bin", 30);
    expect(a).not.toBe(b);
  });

  it("drops directories before touching the file name", () => {
    const out = truncateCaptureName("2026-08/day1/capture.bin", 20);
    expect(out.endsWith("/capture.bin")).toBe(true);
    expect(out.length).toBeLessThanOrEqual(20);
  });

  it("truncates the basename when it cannot fit on its own", () => {
    const out = truncateCaptureName("2026-08/a_very_long_capture_name.bin", 14);
    expect(out).toHaveLength(14);
    expect(out.endsWith(".bin")).toBe(true);
  });
});

describe("capture control", () => {
  it("fetchCaptureStatus returns the status as sent", async () => {
    const { fetchCaptureStatus } = await import("./api");
    const status = { state: "idle", busy: false, job: null, runs: [], current: null, countdown_remaining_s: null, error: null,
      preflight: { checked_at: 1, board_reachable: true, webcam_busy: false, webcam_holder: null, disk_free_mb: 1000, link: "wired", link_detail: "cable (eth1)", board_address: "192.0.2.10", capture_lock_busy: false, checking: false },
      log: ["web: ready"], script: "/x/capture_mtk_hourly.sh", capture_dir: "/x/captures", board: "192.0.2.10", wired_iface: "eth1", wifi_ssid: null, webcam_dev: null, limits: { duration_s: [10, 3300] } };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ json: status })));
    const s = await fetchCaptureStatus();
    expect(s.state).toBe("idle");
    expect(s.preflight.link).toBe("wired");
    expect(s.wired_iface).toBe("eth1");
    expect(vi.mocked(fetch).mock.calls[0][0]).toBe("/api/capture/status");
  });

  it("startCapture POSTs the request as JSON and surfaces the server's detail on 409", async () => {
    const { startCapture } = await import("./api");
    const fetchMock = vi.fn().mockResolvedValue(mockResponse({ json: { state: "countdown", busy: true, runs: [], log: [] } }));
    vi.stubGlobal("fetch", fetchMock);
    const s = await startCapture({ duration_s: 60, delay_s: 10, count: 3, gap_s: 0, scenario: "fan", label: false });
    expect(s.state).toBe("countdown");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/capture/start");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ duration_s: 60, delay_s: 10, count: 3, gap_s: 0, scenario: "fan", label: false });

    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ ok: false, status: 409, json: { detail: "a capture job is already running; stop it first" } })));
    await expect(startCapture({ duration_s: 60, delay_s: 0, count: 1, gap_s: 0, label: true }))
      .rejects.toThrow(/409.*already running/);
  });

  it("stopCapture POSTs and returns the status", async () => {
    const { stopCapture } = await import("./api");
    const fetchMock = vi.fn().mockResolvedValue(mockResponse({ json: { state: "idle", busy: false, runs: [], log: [] } }));
    vi.stubGlobal("fetch", fetchMock);
    const s = await stopCapture();
    expect(s.busy).toBe(false);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/capture/stop");
    expect(fetchMock.mock.calls[0][1].method).toBe("POST");
  });
});

describe("defaultCapture", () => {
  const f = (name: string, mb: number) => ({ filename: name, path: `/c/${name}`, size_bytes: mb * 1e6, mtime: 0 });
  it("skips a multi-hour session that is newest, for the newest one-minute capture", () => {
    const list = [f("long.bin", 1725), f("a.bin", 11), f("b.bin", 10.7), f("c.bin", 11.1)];
    expect(defaultCapture(list).filename).toBe("a.bin");
  });
  it("falls back to the newest when every capture is long", () => {
    const list = [f("x.bin", 1700), f("y.bin", 1600)];
    expect(defaultCapture(list).filename).toBe("x.bin");
  });
});
