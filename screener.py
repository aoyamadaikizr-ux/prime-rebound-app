import io
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf


JPX_LIST_URL = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
JPX_MISC_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"

TREND_SECTOR_THEMES: dict[str, list[str]] = {
    "電気機器": ["AI・半導体", "フィジカルAI"],
    "機械": ["フィジカルAI", "FA・ロボット"],
    "精密機器": ["半導体・計測", "ヘルスケア"],
    "銀行業": ["金利上昇・金融", "株主還元・バリュー"],
    "保険業": ["金利上昇・金融", "株主還元・バリュー"],
    "その他金融業": ["金利上昇・金融", "累進配当・バリュー"],
    "情報・通信業": ["サイバーセキュリティ", "AI・DX"],
    "輸送用機器": ["造船・防衛", "モビリティ"],
    "化学": ["半導体材料", "高配当・DOE改善"],
    "鉄鋼": ["株主還元・バリュー", "インフラ・造船"],
    "非鉄金属": ["AIデータセンター・電線", "資源"],
    "建設業": ["データセンター・インフラ", "株主還元"],
    "卸売業": ["商社・資源", "株主還元・バリュー"],
}


def read_excel_any(content: bytes) -> pd.DataFrame | None:
    for engine in (None, "xlrd", "openpyxl"):
        try:
            if engine is None:
                return pd.read_excel(io.BytesIO(content))
            return pd.read_excel(io.BytesIO(content), engine=engine)
        except Exception:
            continue
    return None


def parse_jpx_dataframe(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    cols = [str(c).strip() for c in df.columns]
    df.columns = cols

    market_col = next((c for c in cols if "市場" in c), None)
    code_col = next(
        (c for c in cols if c == "コード" or ("コード" in c and "業種" not in c and "規模" not in c)),
        None,
    )
    name_col = next((c for c in cols if "銘柄名" in c or "会社名" in c), None)
    sector_col = next((c for c in cols if "33業種区分" in c), None)
    if not sector_col:
        sector_col = next((c for c in cols if "33業種" in c and "コード" not in c), None)

    if not (market_col and code_col and name_col):
        return {}

    prime_df = df[df[market_col].astype(str).str.contains("プライム", na=False)]
    stocks: dict[str, dict[str, str]] = {}
    for _, row in prime_df.iterrows():
        raw_code = str(row[code_col]).strip()
        if raw_code.endswith(".0"):
            raw_code = raw_code[:-2]
        if not raw_code or raw_code == "nan":
            continue

        name = str(row[name_col]).strip()
        if not name or name == "nan" or name.isdigit():
            continue

        sector = str(row[sector_col]).strip() if sector_col else "その他"
        if not sector or sector == "nan" or sector == "-":
            sector = "その他"

        ticker = f"{raw_code}.T"
        stocks[ticker] = {
            "code": raw_code,
            "name": name,
            "sector": sector,
        }
    return stocks


def fetch_prime_stocks() -> dict[str, dict[str, str]]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": JPX_MISC_PAGE,
    }

    try:
        res = requests.get(JPX_LIST_URL, headers=headers, timeout=25)
        if res.status_code == 200 and len(res.content) > 10000:
            df = read_excel_any(res.content)
            if df is not None:
                stocks = parse_jpx_dataframe(df)
                if len(stocks) > 1000:
                    print(f"Loaded {len(stocks)} stocks from JPX Excel.")
                    return stocks
    except Exception as e:
        print(f"JPX Excel fetch skipped: {e}")

    try:
        page = requests.get(JPX_MISC_PAGE, headers=headers, timeout=20)
        if page.status_code == 200:
            m = re.search(r'href="([^"]+\.xls[x]?)"', page.text)
            if m:
                href = m.group(1)
                xls_url = href if href.startswith("http") else f"https://www.jpx.co.jp{href}"
                res = requests.get(xls_url, headers=headers, timeout=25)
                df = read_excel_any(res.content)
                if df is not None:
                    stocks = parse_jpx_dataframe(df)
                    if len(stocks) > 1000:
                        print(f"Loaded {len(stocks)} stocks from dynamic JPX link: {xls_url}")
                        return stocks
    except Exception as e:
        print(f"Dynamic JPX link skipped: {e}")

    raise RuntimeError("JPXからの東証プライム銘柄・企業名一覧の取得に失敗しました。")


def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)


def evaluate_exit_signal(
    last_close: float,
    prev_close: float,
    high_120: float,
    low_120: float,
    ma25_val: float,
    rsi14: float,
    prev_rsi: float,
) -> dict:
    half_rebound = low_120 + (high_120 - low_120) * 0.5
    tp1_price = round(max(ma25_val, half_rebound), 1)
    tp2_price = round(low_120 + (high_120 - low_120) * 0.75, 1)
    stop_price = round(max(low_120 * 0.98, last_close * 0.93), 1)
    trailing_stop_price = round(max(stop_price, last_close * 0.95), 1)

    expected_upside_pct = round(((tp1_price - last_close) / last_close) * 100, 1)
    downside_risk_pct = round(((stop_price - last_close) / last_close) * 100, 1)

    signal = "HOLD_
