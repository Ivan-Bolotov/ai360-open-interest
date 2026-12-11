"""Download public MOEX history with cached, validated pagination."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
RAW.mkdir(parents=True, exist_ok=True)
BASE = "https://iss.moex.com/iss"
CLIENT = httpx.Client(
    proxy=os.environ.get("HTTPS_PROXY"), trust_env=False,
    timeout=60, follow_redirects=True,
    limits=httpx.Limits(max_connections=12, max_keepalive_connections=12),
)
START = "2025-01-01"
END = "2026-10-31"
MONTH_CODES = "FGHJKMNQUVXZ"
RATE_LOCK = threading.Lock()
LAST_REQUEST = 0.0


def fetch(path, params):
    global LAST_REQUEST
    params = {**params, "iss.meta": "off"}
    url = str(httpx.URL(BASE + path, params=params))
    key = hashlib.sha256(url.encode()).hexdigest()
    target = RAW / f"{key}.json"
    if target.exists():
        return json.loads(target.read_text())
    if os.environ.get("MOEX_CACHE_ONLY") == "1":
        raise FileNotFoundError(f"Missing cached response: {url} ({target.name})")
    for attempt in range(12):
        try:
            with RATE_LOCK:
                time.sleep(max(0, 0.45 - (time.monotonic() - LAST_REQUEST)))
                LAST_REQUEST = time.monotonic()
            response = CLIENT.get(url)
            if response.status_code == 429:
                wait = min(60, max(15, 5*attempt))
                time.sleep(wait)
                continue
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError("Unexpected response")
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps({"url": url, "response": result}))
            temporary.replace(target)
            return {"url": url, "response": result}
        except (httpx.HTTPError, ValueError):
            if attempt == 11:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError(f"Rate limit persisted: {path}")


def table(path, params, block, page_size):
    rows = []
    offset = 0
    seen_pages = set()
    while True:
        result = fetch(path, {**params, "start": offset})["response"]
        item = result[block]
        fingerprint = hashlib.sha256(json.dumps(item["data"]).encode()).hexdigest()
        if item["data"] and fingerprint in seen_pages:
            raise RuntimeError(f"Endpoint repeats pages / ignores start: {path}")
        seen_pages.add(fingerprint)
        rows.extend(item["data"])
        if len(item["data"]) < page_size:
            break
        offset += len(item["data"])
    return pd.DataFrame(rows, columns=item["columns"])


def futoi_day(ticker, day):
    frame = table(
        f"/analyticalproducts/futoi/securities/{ticker}.json",
        {"from": day, "till": day}, "futoi", 1000,
    )
    if len(frame):
        actual = pd.to_datetime(frame.tradedate)
        if not actual.eq(pd.Timestamp(day)).all():
            raise ValueError(f"Wrong dates for {ticker} {day}")
    return frame


def histories(secid):
    frame = table(
        f"/history/engines/futures/markets/forts/securities/{secid}.json",
        {"from": "2024-12-01", "till": END}, "history", 100,
    )
    return frame


def parallel(tasks, function, label):
    outputs = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(function, *args): args for args in tasks}
        for number, future in enumerate(as_completed(futures), 1):
            outputs.append(future.result())
            if number % 50 == 0 or number == len(tasks):
                print(f"{label}: {number}/{len(tasks)}", flush=True)
    return outputs


def download_oi():
    for ticker, start in [("NG", START), ("BR", START), ("NR", "2025-07-14")]:
        destination = ROOT / f"data/processed/{ticker}_oi.parquet"
        if destination.exists():
            continue
        days = pd.date_range(start, END, freq="D").strftime("%Y-%m-%d")
        frames = parallel([(ticker, day) for day in days], futoi_day, ticker)
        frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
        frame = frame.drop_duplicates().sort_values(["tradedate", "tradetime", "clgroup"])
        frame.to_parquet(destination, index=False)
        print(ticker, len(frame), frame.tradedate.min(), frame.tradedate.max(), flush=True)


def download_history():
    destination = ROOT / "data/processed/daily_history.parquet"
    if destination.exists():
        return
    contracts = [
        f"{ticker}{code}{year % 10}" for ticker in ["NG", "BR", "NR"]
        for year in [2025, 2026, 2027] for month, code in enumerate(MONTH_CODES, 1)
        if year < 2027 or month <= 2
    ]
    frames = parallel([(secid,) for secid in contracts], histories, "daily history")
    frame = pd.concat([f for f in frames if len(f)], ignore_index=True).drop_duplicates()
    frame.to_parquet(destination, index=False)
    print("history rows", len(frame), "columns", frame.columns.tolist(), flush=True)


def select_contracts():
    history = pd.read_parquet(ROOT / "data/processed/daily_history.parquet")
    history["date"] = pd.to_datetime(history.TRADEDATE)
    history["ticker"] = history.SECID.str.extract(r"^(NG|BR|NR)")
    choices = []
    for ticker in ["NG", "BR", "NR"]:
        asset = history[history.ticker.eq(ticker)].copy()
        volume = asset.pivot_table(index="date", columns="SECID", values="VOLUME", aggfunc="sum").fillna(0)
        for position in range(1, len(volume)):
            day = volume.index[position]
            previous = volume.iloc[position - 1].sort_values(ascending=False)
            # Choose solely from the previous trading date. If the selected
            # contract has no executable bars today, the sample is excluded.
            valid = previous[previous.gt(0)]
            if len(valid) and pd.Timestamp(START) <= day <= pd.Timestamp(END):
                choices.append({"ticker": ticker, "date": day.strftime("%Y-%m-%d"), "secid": valid.index[0], "selection_date": volume.index[position - 1].strftime("%Y-%m-%d")})
    pd.DataFrame(choices).to_csv(ROOT / "data/processed/contract_schedule.csv", index=False)


def candles_for_contract(secid, start, end):
    return table(
        f"/engines/futures/markets/forts/securities/{secid}/candles.json",
        {"from": start, "till": end, "interval": 1}, "candles", 500,
    ).assign(secid=secid)


def download_prices():
    schedule = pd.read_csv(ROOT / "data/processed/contract_schedule.csv")
    destination = ROOT / "data/processed/minute_prices.parquet"
    if destination.exists():
        return
    tasks = []
    for secid, group in schedule.groupby("secid"):
        tasks.append((secid, group.date.min(), group.date.max()))
    frames = parallel(tasks, candles_for_contract, "minute candles")
    frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
    frame = frame.drop_duplicates(["secid", "begin"]).sort_values(["secid", "begin"])
    frame.to_parquet(destination, index=False)
    print("minute rows", len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["oi", "history", "prices"])
    args = parser.parse_args()
    if args.stage == "oi":
        download_oi()
    elif args.stage == "history":
        download_history()
        select_contracts()
    else:
        download_prices()
