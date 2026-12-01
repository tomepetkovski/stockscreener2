"""
FastAPI wrapper around the Institutional Breakout & Investment Terminal.

It imports your existing Streamlit file as a plain Python module (no edits
needed) and exposes its engines over HTTP so the Vercel frontend can use them.

Run locally:   uvicorn api:app --host 0.0.0.0 --port 8000
Run on server: single worker only (jobs are kept in memory).

Env vars
--------
TERMINAL_MODULE   module name of your Streamlit file, without .py   (default: streamlit_app)
API_TOKEN         if set, every /api/* call except /api/health needs header  x-api-key: <token>
ALLOWED_ORIGINS   comma separated CORS origins                      (default: the vercel app)
WORKERS           threads used per scan                             (default: 3)
MAX_SYMBOLS       hard cap of symbols per scan                      (default: 40)
SCAN_DEADLINE_S   max seconds a scan may run, partial result kept   (default: 900)
MARKET_TTL_S      cache time of the market panel                    (default: 600)
AUTO_SCAN_HOURS   >0 runs the default watchlist scan on a timer    (default: 0 = off)
FINNHUB_API_KEYS, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  as in your Streamlit app
"""
from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import threading
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import asynccontextmanager
from dataclasses import is_dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

log = logging.getLogger("terminal_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# 0. Streamlit shim: your file does `import streamlit as st` at the top.
#    On the API server we do not want to install/run Streamlit, so a tiny
#    stand-in module is registered when the real one is missing.
# ---------------------------------------------------------------------------
try:
    import streamlit  # noqa: F401
except Exception:
    _shim = types.ModuleType("streamlit")
    _shim.secrets = {}  # code does: 'finnhub' in st.secrets  -> False

    def _decorator(*a, **k):
        if a and callable(a[0]) and not k:
            return a[0]
        return lambda f: f

    _shim.cache_data = _decorator
    _shim.cache_resource = _decorator
    sys.modules["streamlit"] = _shim

# ---------------------------------------------------------------------------
# 1. Config + import of the terminal module
# ---------------------------------------------------------------------------
MODULE = os.environ.get("TERMINAL_MODULE", "streamlit_app")
API_TOKEN = os.environ.get("API_TOKEN", "")
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "https://tom-equity-scope.vercel.app").split(",")
    if o.strip()
]
WORKERS = int(os.environ.get("WORKERS", "3"))
MAX_SYMBOLS = int(os.environ.get("MAX_SYMBOLS", "40"))
SCAN_DEADLINE_S = int(os.environ.get("SCAN_DEADLINE_S", "900"))
MARKET_TTL_S = int(os.environ.get("MARKET_TTL_S", "600"))
AUTO_SCAN_HOURS = float(os.environ.get("AUTO_SCAN_HOURS", "0"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
it = importlib.import_module(MODULE)

WATCHLISTS: Dict[str, List[str]] = {
    "Stocks": "AAPL MSFT NVDA TSLA AMZN GOOGL AMD META JPM LLY AVGO CRM".split(),
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD"],
    "Forex": ["EURUSD=X", "GBPUSD=X", "USDJPY=X"],
}


# ---------------------------------------------------------------------------
# 2. JSON sanitising (numpy / pandas / dataclasses / NaN -> plain JSON)
# ---------------------------------------------------------------------------
def jsonable(o: Any, _depth: int = 0) -> Any:
    if _depth > 8:
        return None
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return [jsonable(x, _depth + 1) for x in o.tolist()[:500]]
    if isinstance(o, pd.Series):
        return jsonable(o.tail(200).to_dict(), _depth + 1)
    if isinstance(o, pd.DataFrame):
        return None  # chart data is served by /api/chart/{symbol}
    if isinstance(o, dict):
        return {str(k): jsonable(v, _depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v, _depth + 1) for v in o]
    if is_dataclass(o) and not isinstance(o, type):
        return jsonable(vars(o), _depth + 1)
    if hasattr(o, "__dict__"):
        return jsonable(vars(o), _depth + 1)
    return str(o)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 3. Tiny TTL cache for the heavy market panel
# ---------------------------------------------------------------------------
_CACHE: Dict[str, Tuple[float, Any]] = {}
_CACHE_LOCK = threading.Lock()


def cached(key: str, ttl: int, fn):
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        val = fn()
        _CACHE[key] = (time.time(), val)
        return val


def market_snapshot() -> Dict[str, Any]:
    regime = it.MarketRegimeEngine.analyze()
    sectors = it.SectorRotationEngine.analyze()
    breadth = it.MarketBreadthEngine.analyze()
    regime["market_breadth"] = {"pct_above_ma": breadth.get("pct_above_50dma", 50)}
    try:
        regime["_macro"] = it.MacroSentimentEngine.snapshot()
    except Exception:
        log.exception("macro snapshot failed")

    out: Dict[str, Any] = {"regime": regime, "sectors": sectors, "breadth": breadth, "asof": now_iso()}
    try:
        pressure = it.compute_market_pressure(regime, breadth, sectors)
        accel = it.compute_rotation_acceleration(sectors)
        out.update(
            pressure=pressure,
            state=it.classify_market_state(pressure, regime.get("_overall", "NEUTRAL")),
            warning=it.detect_rotation_divergence(sectors, breadth),
            acceleration=accel,
            dominance=it.compute_sector_dominance(sectors),
            transition_risk=it.compute_regime_transition_risk(pressure, breadth, accel),
        )
    except Exception:
        log.exception("dashboard metrics failed")
    return out


def market_payload() -> Dict[str, Any]:
    snap = cached("market", MARKET_TTL_S, market_snapshot)
    out = dict(snap)
    sectors = dict(snap.get("sectors") or {})
    # ranked is a list of (symbol, dict) tuples -> list of flat dicts for the UI
    sectors["ranked"] = [{"symbol": sym, **(d or {})} for sym, d in sectors.get("ranked", [])]
    out["sectors"] = sectors
    return jsonable(out)


# ---------------------------------------------------------------------------
# 4. Scan engine (same pipeline as the Streamlit "SCAN" button)
# ---------------------------------------------------------------------------
class ScanRequest(BaseModel):
    symbols: List[str] = Field(default_factory=list)
    asset_class: str = "Stocks"
    min_confidence: float = 40.0
    use_order_flow: bool = True
    use_ml: bool = True
    use_mtf_ema: bool = False
    use_monte_carlo: bool = False
    top_n: int = 30


JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_SCAN_LOCK = threading.Lock()
_CURRENT: Optional[str] = None
LATEST: Dict[str, Any] = {}


def _set(job_id: str, **kw: Any) -> None:
    with _JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kw)


def _trim_jobs(keep: int = 20) -> None:
    if len(JOBS) > keep:
        for k in sorted(JOBS, key=lambda j: JOBS[j].get("created", 0))[: len(JOBS) - keep]:
            JOBS.pop(k, None)


def _clean_symbols(req: ScanRequest) -> List[str]:
    seen: List[str] = []
    for s in req.symbols:
        s = s.strip().upper()
        if s and s not in seen:
            seen.append(s)
    if not seen:
        seen = list(WATCHLISTS.get(req.asset_class, WATCHLISTS["Stocks"]))
    return seen[:MAX_SYMBOLS]


def _flow_reference(asset_class: str) -> Dict[str, Any]:
    ref: Dict[str, Any] = {}
    sym, key = {"Crypto": ("BTC-USD", "BTC_1m_pct"), "Forex": ("DX-Y.NYB", "DXY_1m_pct")}.get(
        asset_class, (None, None)
    )
    if sym:
        try:
            d = it.normalize_ohlcv(it.safe_yf_download(sym, period="6mo", interval="1d", auto_adjust=True))
            r = it.ProposalEngine._return_n_bars_pct(d, 22)
            if r is not None:
                ref[key] = r
        except Exception:
            log.exception("flow reference failed")
    return ref


def _fetch_one(sym: str, req: ScanRequest, regime: Dict, sectors: Dict, flow_ref: Dict):
    tf = it.fetch_multi_timeframe(sym)
    df = tf.get("daily")
    if df is None or len(df) == 0:
        return None
    return it.ProposalEngine.build(
        sym,
        df,
        regime,
        sector_rotation=sectors,
        df_weekly=tf.get("weekly"),
        asset_class=req.asset_class,
        flow_reference=flow_ref,
        use_order_flow=req.use_order_flow,
        use_ml=req.use_ml,
        use_mtf_ema=req.use_mtf_ema,
        use_monte_carlo=req.use_monte_carlo,
    )


def _effective_conf(p: Any) -> float:
    conf = float(getattr(p, "ai_confidence", 0) or 0)
    d = getattr(p, "direction", None)
    return conf if d == "LONG" else (100 - conf) if d == "SHORT" else 0.0


def run_job(job_id: str, req: ScanRequest) -> None:
    global LATEST
    try:
        _set(job_id, status="running", stage="market", progress=0.0)
        snap = cached("market", MARKET_TTL_S, market_snapshot)
        regime = dict(snap["regime"])
        sectors = snap["sectors"]
        flow_ref = _flow_reference(req.asset_class)

        symbols = req.symbols
        total = max(len(symbols), 1)
        _set(job_id, stage="scanning", total=len(symbols), done=0)

        results: List[Any] = []
        errors = 0
        done = 0
        partial = False
        ex = ThreadPoolExecutor(max_workers=WORKERS)
        try:
            futs = {ex.submit(_fetch_one, s, req, regime, sectors, flow_ref): s for s in symbols}
            try:
                for f in as_completed(futs, timeout=SCAN_DEADLINE_S):
                    done += 1
                    try:
                        r = f.result()
                        if r is not None:
                            results.append(r)
                    except Exception:
                        errors += 1
                        log.exception("symbol failed: %s", futs[f])
                    _set(job_id, done=done, progress=round(done / total, 3))
            except FutureTimeout:
                partial = True
                log.warning("scan deadline reached after %s/%s symbols", done, len(symbols))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        _set(job_id, stage="ranking")
        props = [p for p in results if _effective_conf(p) >= req.min_confidence]

        try:
            props = it.enrich_finalists(
                props,
                df_fn=lambda s: it._download_timeframe(s, "2y", "1d"),
                top_n=15,
                include_options=(req.asset_class == "Stocks"),
            )
        except Exception:
            log.exception("enrich_finalists failed")

        props.sort(key=lambda x: (getattr(x, "decision", {}) or {}).get("score", 0), reverse=True)

        if len(props) >= 2:
            try:
                sizes = it.CorrelationMatrixEngine.compute_exposure_adjustment(props).get("new_sizes", {})
                for p in props:
                    ns = sizes.get(getattr(p, "symbol", ""))
                    if ns is not None:
                        p.position_size_pct = float(ns)
            except Exception:
                log.exception("correlation adjustment failed")

        budget: Any = {}
        try:
            props, budget = it.finalize_proposals(
                props, regime, journal=it.JOURNAL, constructor=it.PortfolioConstructor()
            )
        except Exception:
            log.exception("finalize_proposals failed")

        result = {
            "asof": now_iso(),
            "request": req.model_dump() if hasattr(req, "model_dump") else req.dict(),
            "regime_overall": regime.get("_overall"),
            "regime_score": regime.get("_score"),
            "scanned": len(symbols),
            "errors": errors,
            "partial": partial,
            "found": len(props),
            "proposals": [jsonable(p) for p in props[: req.top_n]],
            "budget": jsonable(budget),
        }
        LATEST = result
        _set(job_id, status="done", stage="done", progress=1.0, result=result, finished=time.time())
    except Exception as e:  # never leave a job hanging
        log.exception("scan job crashed")
        _set(job_id, status="error", error=str(e), finished=time.time())


def _launch(req: ScanRequest) -> Tuple[Optional[str], bool]:
    """Start a scan unless one is already running. Returns (job_id, started)."""
    global _CURRENT
    req.symbols = _clean_symbols(req)
    if not _SCAN_LOCK.acquire(blocking=False):
        return _CURRENT, False

    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        JOBS[job_id] = {"status": "queued", "created": time.time(), "progress": 0.0, "total": len(req.symbols)}
        _trim_jobs()
    _CURRENT = job_id

    def target() -> None:
        global _CURRENT
        try:
            run_job(job_id, req)
        finally:
            _CURRENT = None
            _SCAN_LOCK.release()

    threading.Thread(target=target, daemon=True, name=f"scan-{job_id[:6]}").start()
    return job_id, True


def _auto_scan_loop() -> None:
    while True:
        try:
            _launch(ScanRequest(symbols=WATCHLISTS["Stocks"], min_confidence=40))
        except Exception:
            log.exception("auto scan failed")
        time.sleep(max(AUTO_SCAN_HOURS, 0.1) * 3600)


# ---------------------------------------------------------------------------
# 5. HTTP API
# ---------------------------------------------------------------------------
def auth(x_api_key: Optional[str] = Header(default=None)) -> None:
    if API_TOKEN and x_api_key != API_TOKEN:
        raise HTTPException(status_code=401, detail="invalid api key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if AUTO_SCAN_HOURS > 0:
        threading.Thread(target=_auto_scan_loop, daemon=True, name="auto-scan").start()
        log.info("auto scan every %.1f h", AUTO_SCAN_HOURS)
    yield


app = FastAPI(title="Institutional Breakout Terminal API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

protected = APIRouter(prefix="/api", dependencies=[Depends(auth)])


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "module": MODULE, "time": now_iso(), "scan_running": _CURRENT is not None}


@protected.get("/market")
def market() -> Dict[str, Any]:
    try:
        return market_payload()
    except Exception as e:
        log.exception("market failed")
        raise HTTPException(status_code=502, detail=f"market data failed: {e}")


@protected.post("/scan")
def start_scan(req: ScanRequest) -> Dict[str, Any]:
    job_id, started = _launch(req)
    return {"job_id": job_id, "started": started, "already_running": not started}


@protected.get("/scan/{job_id}")
def scan_status(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = dict(JOBS.get(job_id) or {})
    if not job:
        return {"status": "unknown"}
    return jsonable(job)


@protected.get("/latest")
def latest() -> Dict[str, Any]:
    return LATEST or {"status": "empty"}


@protected.get("/chart/{symbol}")
def chart(symbol: str, bars: int = Query(120, ge=20, le=500)) -> Dict[str, Any]:
    df = it._download_timeframe(symbol.upper(), "2y", "1d")
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail="no data")
    close = df["close"]
    ema = {n: close.ewm(span=n, adjust=False).mean() for n in (9, 21, 50)}
    d = df.tail(bars)
    candles = []
    for ts, row in d.iterrows():
        candles.append(
            {
                "t": ts.strftime("%Y-%m-%d"),
                "o": float(row["open"]),
                "h": float(row["high"]),
                "l": float(row["low"]),
                "c": float(row["close"]),
                "v": float(row["volume"]),
            }
        )
    return {
        "symbol": symbol.upper(),
        "candles": candles,
        "ema": {f"ema{n}": [jsonable(float(x)) for x in s.tail(bars)] for n, s in ema.items()},
    }


app.include_router(protected)
