// Client helpers for the Python backend (via the /api proxy route).

export type ScanRequest = {
  symbols: string[];
  asset_class?: "Stocks" | "Crypto" | "Forex";
  min_confidence?: number;
  use_order_flow?: boolean;
  use_ml?: boolean;
  use_mtf_ema?: boolean;
  use_monte_carlo?: boolean;
  top_n?: number;
};

export type Proposal = {
  symbol: string;
  direction: "LONG" | "SHORT";
  entry_price: number;
  stop_loss: number;
  tp_1: number;
  tp_2: number;
  tp_3: number;
  risk_reward: number;
  ai_confidence: number;
  ai_grade: string;
  setup_type: string;
  position_size_pct: number;
  hold_period: string;
  thesis: string;
  short_term_score: number;
  signals: string[];
  [key: string]: unknown;
};

export type ScanJob = {
  status: "queued" | "running" | "done" | "error" | "unknown";
  stage?: string;
  progress?: number;
  done?: number;
  total?: number;
  error?: string;
  result?: {
    asof: string;
    scanned: number;
    found: number;
    errors: number;
    partial: boolean;
    regime_overall?: string;
    proposals: Proposal[];
  };
};

async function j<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`${res.status} ${body.slice(0, 200)}`);
  }
  return res.json() as Promise<T>;
}

export const getMarket = () => fetch("/api/market", { cache: "no-store" }).then(j<any>);
export const getLatest = () => fetch("/api/latest", { cache: "no-store" }).then(j<any>);
export const getChart = (symbol: string, bars = 120) =>
  fetch(`/api/chart/${encodeURIComponent(symbol)}?bars=${bars}`, { cache: "no-store" }).then(j<any>);

/** Starts a scan and polls until it finishes (or attaches to a scan that is already running). */
export async function runScan(
  req: ScanRequest,
  onProgress?: (job: ScanJob) => void,
  maxWaitMs = 15 * 60_000
): Promise<NonNullable<ScanJob["result"]>> {
  const start = await fetch("/api/scan", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(req),
  }).then(j<{ job_id: string | null }>);

  if (!start.job_id) throw new Error("backend did not return a job id");

  const t0 = Date.now();
  while (Date.now() - t0 < maxWaitMs) {
    await new Promise((r) => setTimeout(r, 2500));
    const job = await fetch(`/api/scan/${start.job_id}`, { cache: "no-store" }).then(j<ScanJob>);
    onProgress?.(job);
    if (job.status === "done" && job.result) return job.result;
    if (job.status === "error" || job.status === "unknown") {
      throw new Error(job.error ?? `scan ${job.status}`);
    }
  }
  throw new Error("scan timed out");
}
