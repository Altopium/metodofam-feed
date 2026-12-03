import os
import io
import re
import time
import json
import gzip
import pickle
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except Exception:
    cffi_requests = None
    HAS_CFFI = False

DATA_DIR = "data"
UNIVERSE_FILE = os.path.join(DATA_DIR, "fam_sp500_universe.json")
MASTER_FILE = os.path.join(DATA_DIR, "fam_market_master.pkl.gz")
DELTA_FILE = os.path.join(DATA_DIR, "fam_market_delta.pkl.gz")
META_FILE = os.path.join(DATA_DIR, "fam_feed_meta.json")
INDEX_TICKERS = ["^GSPC", "^SP500TR"]
STOOQ_INDEX_MAP = {"^GSPC": "^spx"}

def _http_get_text(url, timeout=25):
    headers = {
        "User-Agent": "AltopiumMetodoFAM/1.0 (https://github.com; info@altopium.local) Python-requests",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        if r.status_code == 200 and r.text:
            return r.text
    except Exception:
        pass
    if HAS_CFFI:
        r = cffi_requests.get(url, headers=headers, impersonate="chrome", timeout=timeout)
        r.raise_for_status()
        return r.text
    raise RuntimeError(f"Download fallito: {url}")

def _normalize_ticker(t):
    t = str(t).strip().upper()
    return t if t.startswith("^") else t.replace(".", "-")

def _fetch_current_sp500_tickers():
    try:
        csv_txt = _http_get_text("https://githubusercontent.com", timeout=20)
        df = pd.read_csv(io.StringIO(csv_txt))
        if "Symbol" in df.columns:
            tks = sorted({_normalize_ticker(x) for x in df["Symbol"].dropna()})
            if len(tks) >= 450:
                print(f"OK DataHub: {len(tks)} titoli S&P 500.")
                return tks
    except Exception as e:
        print(f"DataHub err: {e}")

    try:
        html = _http_get_text("https://wikipedia.org", timeout=25)
        for tbl in pd.read_html(io.StringIO(html)):
            if "Symbol" in tbl.columns:
                tks = sorted({_normalize_ticker(x) for x in tbl["Symbol"].dropna()})
                if len(tks) >= 450:
                    print(f"OK Wikipedia: {len(tks)} titoli S&P 500.")
                    return tks
    except Exception as e:
        print(f"Wikipedia err: {e}")

    try:
        html = _http_get_text("https://slickcharts.com", timeout=20)
        for tbl in pd.read_html(io.StringIO(html)):
            if "Symbol" in tbl.columns:
                tks = sorted({_normalize_ticker(x) for x in tbl["Symbol"].dropna()})
                if len(tks) >= 450:
                    print(f"OK Slickcharts: {len(tks)} titoli S&P 500.")
                    return tks
    except Exception as e:
        print(f"Slickcharts err: {e}")
    return []

def fetch_sp500_universe_map():
    universe = {}
    if os.path.exists(UNIVERSE_FILE):
        with open(UNIVERSE_FILE, "r", encoding="utf-8") as f:
            universe = json.load(f)

    if len(universe) < 50:
        try:
            page_html = _http_get_text("https://github.com", timeout=20)
            matches = re.findall(r'S%26P%20500%20Historical%20Components%20%26%20Changes[^"\']*\.csv', page_html)
            for fname in sorted(set(matches), reverse=True):
                raw_url = f"https://githubusercontent.com{fname}"
                try:
                    txt = _http_get_text(raw_url, timeout=25)
                    df = pd.read_csv(io.StringIO(txt))
                    if "date" in df.columns and "tickers" in df.columns:
                        for _, row in df.iterrows():
                            d = str(row["date"])[:10]
                            tks = [_normalize_ticker(x) for x in str(row["tickers"]).split(",") if str(x).strip()]
                            if tks:
                                universe[d] = sorted(set(tks))
                        if len(universe) > 50:
                            print(f"OK Storico 30 anni caricato ({len(universe)} date) da {fname}")
                            break
                except Exception:
                    continue
        except Exception as e:
            print(f"Storico HTML err: {e}")

    current_tks = _fetch_current_sp500_tickers()
    if current_tks:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if not universe:
            universe[today_str] = current_tks
        else:
            last_key = sorted(universe.keys())[-1]
            if sorted(set(universe[last_key])) != current_tks:
                universe[today_str] = current_tks

    if not universe:
        raise RuntimeError("Nessun dato universo S&P 500 disponibile.")
    return universe
def _build_yf_session():
    if HAS_CFFI:
        try:
            return cffi_requests.Session(impersonate="chrome")
        except Exception:
            pass
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0 Safari/537.36"})
    return s

def _clean_ohlcv_df(df):
    if df is None or df.empty:
        return pd.DataFrame()
    avail = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Close" not in avail:
        return pd.DataFrame()
    out = df[avail].copy()
    if isinstance(out.index, pd.DatetimeIndex):
        if out.index.tz is not None:
            out.index = out.index.tz_convert("America/New_York").tz_localize(None)
        out.index = out.index.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index().dropna(subset=["Close"])
    for c in ["Open", "High", "Low"]:
        if c not in out.columns:
            out[c] = out["Close"]
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    return out[["Open", "High", "Low", "Close", "Volume"]].astype("float32")

def _download_stooq_single(ticker, start_date):
    stooq_sym = STOOQ_INDEX_MAP.get(ticker)
    if not stooq_sym:
        if ticker.startswith("^"):
            return pd.DataFrame()
        stooq_sym = ticker.lower().replace("-", ".") + ".us"
    try:
        txt = _http_get_text(f"https://stooq.com{stooq_sym}&i=d", timeout=15)
        if not txt or "No data" in txt or "Date,Open" not in txt:
            return pd.DataFrame()
        df = pd.read_csv(io.StringIO(txt))
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date")
        return _clean_ohlcv_df(df[df.index >= pd.to_datetime(start_date)])
    except Exception:
        return pd.DataFrame()

def download_prices_cascade(tickers, start_date, batch_size=80):
    results = {}
    sess = _build_yf_session()
    unique_tks = sorted(set(tickers))
    for i in range(0, len(unique_tks), batch_size):
        chunk = unique_tks[i:i + batch_size]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=start_date, interval="1d", auto_adjust=True, progress=False, threads=True, session=sess, timeout=25)
                if raw is not None and not raw.empty:
                    break
            except Exception:
                pass
            time.sleep(2.0 * (attempt + 1))
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0, lvl1 = raw.columns.get_level_values(0), raw.columns.get_level_values(1)
                for tk in chunk:
                    sub = raw.xs(tk, axis=1, level=1) if tk in lvl1 else (raw.xs(tk, axis=1, level=0) if tk in lvl0 else pd.DataFrame())
                    cleaned = _clean_ohlcv_df(sub)
                    if not cleaned.empty:
                        results[tk] = cleaned
            elif len(chunk) == 1:
                cleaned = _clean_ohlcv_df(raw)
                if not cleaned.empty:
                    results[chunk[0]] = cleaned
        time.sleep(0.4)
    for tk in [t for t in unique_tks if t not in results]:
        stq = _download_stooq_single(tk, start_date)
        if not stq.empty:
            results[tk] = stq
        time.sleep(0.15)
    return results

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    universe = fetch_sp500_universe_map()
    with open(UNIVERSE_FILE, "w", encoding="utf-8") as f:
        json.dump(universe, f, separators=(",", ":"))
    all_tickers = sorted(set(INDEX_TICKERS).union(*universe.values()))
    existing_data = {}
    if os.path.exists(MASTER_FILE):
        try:
            with gzip.open(MASTER_FILE, "rb") as f:
                existing_data = pickle.load(f)
        except Exception:
            existing_data = {}
    if existing_data:
        max_dates = [df.index.max() for df in existing_data.values() if not df.empty]
        last_dt = max(max_dates) if max_dates else pd.Timestamp("1995-01-01")
        start_str = (last_dt - timedelta(days=10)).strftime("%Y-%m-%d")
    else:
        start_str = "1995-01-01"
    print(f"Avvio download prezzi da {start_str} per {len(all_tickers)} simboli...")
    fresh_data = download_prices_cascade(all_tickers, start_str)
    for tk, new_df in fresh_data.items():
        if tk in existing_data and not existing_data[tk].empty:
            merged = pd.concat([existing_data[tk], new_df])
            existing_data[tk] = merged[~merged.index.duplicated(keep="last")].sort_index().astype("float32")
        else:
            existing_data[tk] = new_df.astype("float32")
    with gzip.open(MASTER_FILE, "wb", compresslevel=6) as f:
        pickle.dump(existing_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    cutoff_delta = pd.Timestamp.utcnow().tz_localize(None) - timedelta(days=75)
    delta_data = {tk: df[df.index >= cutoff_delta] for tk, df in existing_data.items() if not df[df.index >= cutoff_delta].empty}
    with gzip.open(DELTA_FILE, "wb", compresslevel=6) as f:
        pickle.dump(delta_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    all_max = [df.index.max() for df in existing_data.values() if not df.empty]
    last_bar = max(all_max).strftime("%Y-%m-%d") if all_max else ""
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump({"updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "last_bar_date": last_bar, "tickers_count": len(existing_data)}, f, indent=2)
    print(f"Completato: {len(existing_data)} simboli fino al {last_bar}.")

if __name__ == "__main__":
    main()
