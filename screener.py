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
FALLBACK_CSV_URLS = [
    "https://raw.githubusercontent.com/stock-analysis-jp/jpx-stock-list/main/data/jpx_stocks.csv",
    "https://raw.githubusercontent.com/ryota-ka/jpx-listed-companies/main/data/companies.csv",
]

FALLBACK_PRIME_STOCKS: dict[str, dict[str, str]] = {
    "7203.T": {"code": "7203", "name": "トヨタ自動車", "sector": "輸送用機器"},
    "8035.T": {"code": "8035", "name": "東京エレクトロン", "sector": "電気機器"},
    "6758.T": {"code": "6758", "name": "ソニーグループ", "sector": "電気機器"},
    "9984.T": {"code": "9984", "name": "ソフトバンクグループ", "sector": "情報・通信業"},
    "8306.T": {"code": "8306", "name": "三菱UFJフィナンシャル・グループ", "sector": "銀行業"},
    "8316.T": {"code": "8316", "name": "三井住友フィナンシャルグループ", "sector": "銀行業"},
    "8766.T": {"code": "8766", "name": "東京海上ホールディングス", "sector": "保険業"},
    "8058.T": {"code": "8058", "name": "三菱商事", "sector": "卸売業"},
    "8001.T": {"code": "8001", "name": "伊藤忠商事", "sector": "卸売業"},
    "6501.T": {"code": "6501", "name": "日立製作所", "sector": "電気機器"},
    "7011.T": {"code": "7011", "name": "三菱重工業", "sector": "機械"},
    "5802.T": {"code": "5802", "name": "住友電気工業", "sector": "非鉄金属"},
    "4063.T": {"code": "4063", "name": "信越化学工業", "sector": "化学"},
    "6857.T": {"code": "6857", "name": "アドバンテスト", "sector": "電気機器"},
    "6920.T": {"code": "6920", "name": "レーザーテック", "sector": "電気機器"},
}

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
    market_col = next((c for c in df.columns if "市場" in str(c)), None)
    code_col = next((c for c in df.columns if "コード" in str(c)), None)
    name_col = next((c for c in df.columns if "銘柄名" in str(c)), None)
    sector_col = next((c for c in df.columns if "33業種" in str(c)), None)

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
        ticker = f"{raw_code}.T"
        name = str(row[name_col]).strip()
        sector = str(row[sector_col]).strip() if sector_col else "その他"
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

    # 1. JPX公式Excelから取得を試行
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

    # 2. JPXページから最新の .xls / .xlsx リンクを自動検出して取得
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

    # 3. ミラーCSVから取得
    for url in FALLBACK_CSV_URLS:
        try:
            res = requests.get(url, headers=headers, timeout=20)
            if res.status_code == 200:
                df = pd.read_csv(io.StringIO(res.text))
                stocks = parse_jpx_dataframe(df)
                if len(stocks) > 1000:
                    print(f"Loaded {len(stocks)} stocks from fallback CSV.")
                    return stocks
        except Exception as e:
            print(f"Fallback CSV skipped ({url}): {e}")

    print("External stock list unavailable; using built-in Prime fallback list.")
    return FALLBACK_PRIME_STOCKS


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

    expected_upside_pct = round(((tp1_price - last_close) / last_close) * 100, 1)
    downside_risk_pct = round(((stop_price - last_close) / last_close) * 100, 1)

    signal = "HOLD_OR_BUY"
    reason = "反発初動・第1目標まで余地あり"

    if last_close <= stop_price:
        signal = "STOP_LOSS"
        reason = f"損切りライン（{stop_price}円）割れ：底打ち失敗リスク"
    elif rsi14 >= 70.0 and rsi14 < prev_rsi:
        signal = "TAKE_PROFIT"
        reason = f"RSI過熱（{round(rsi14, 1)}）から反落：利確推奨"
    elif last_close >= tp2_price:
        signal = "TAKE_PROFIT"
        reason = f"第2利確目標（{tp2_price}円）到達：戻り一巡"
    elif last_close >= tp1_price and last_close < prev_close:
        signal = "PARTIAL_PROFIT"
        reason = f"第1目標（{tp1_price}円）到達後に陰転：半分利確検討"

    return {
        "exit_signal": signal,
        "exit_reason": reason,
        "tp1_price": tp1_price,
        "tp2_price": tp2_price,
        "stop_price": stop_price,
        "upside_to_tp1_%": expected_upside_pct,
        "risk_to_stop_%": downside_risk_pct,
    }


def analyze_single_stock(ticker: str, info: dict[str, str], close: pd.Series, volume: pd.Series) -> dict | None:
    close = close.dropna()
    if len(close) < 60:
        return None
    volume = volume.reindex(close.index).fillna(0)

    ma25 = close.rolling(25).mean()
    rsi14 = calc_rsi(close, 14)
    vol_ma20 = volume.rolling(20).mean()

    lookback = min(len(close), 120)
    high_120 = float(close.iloc[-lookback:].max())
    low_120 = float(close.iloc[-lookback:].min())

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    last_rsi = float(rsi14.iloc[-1])
    prev_rsi = float(rsi14.iloc[-2])
    min_rsi_5d = float(rsi14.iloc[-5:].min())
    ma25_val = float(ma25.iloc[-1])

    if high_120 <= 0 or low_120 <= 0 or prev_close <= 0:
        return None

    drawdown_120d = ((last_close - high_120) / high_120) * 100
    near_low_pct = ((last_close - low_120) / low_120) * 100
    daily_ret_pct = ((last_close - prev_close) / prev_close) * 100
    vol_ratio = float(volume.iloc[-1] / vol_ma20.iloc[-1]) if vol_ma20.iloc[-1] > 0 else 0.0

    avg_turnover = last_close * float(vol_ma20.iloc[-1])
    if avg_turnover < 100_000_000:
        return None

    is_bottom_zone = (drawdown_120d <= -12.0) and (near_low_pct <= 10.0)
    is_oversold_rebound = (min_rsi_5d <= 38.0) and (last_rsi > prev_rsi) and (daily_ret_pct > 0)
    has_volume = vol_ratio >= 1.15

    if not (is_bottom_zone and is_oversold_rebound and has_volume):
        return None

    sector = info["sector"]
    themes = TREND_SECTOR_THEMES.get(sector, [])
    is_trend = len(themes) > 0

    exit_plan = evaluate_exit_signal(
        last_close=last_close,
        prev_close=prev_close,
        high_120=high_120,
        low_120=low_120,
        ma25_val=ma25_val,
        rsi14=last_rsi,
        prev_rsi=prev_rsi,
    )

    rr_ratio = (
        round(exit_plan["upside_to_tp1_%"] / abs(exit_plan["risk_to_stop_%"]), 2)
        if exit_plan["risk_to_stop_%"] < 0
        else 0.0
    )

    rsi_score = max(0.0, (40.0 - last_rsi) * 1.2)
    vol_score = min(25.0, max(0.0, (vol_ratio - 1.0) * 15.0))
    trend_bonus = 15.0 if is_trend else 0.0
    rr_bonus = 10.0 if rr_ratio >= 1.5 else 0.0
    score = round(rsi_score + vol_score + trend_bonus + rr_bonus, 1)

    return {
        "score": score,
        "code": info["code"],
        "name": info["name"],
        "ticker": ticker,
        "sector": sector,
        "is_trend": is_trend,
        "themes": " / ".join(themes) if themes else "その他",
        "close": round(last_close, 1),
        "daily_chg_pct": round(daily_ret_pct, 2),
        "drawdown_120d_pct": round(drawdown_120d, 1),
        "rsi14": round(last_rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "risk_reward": rr_ratio,
        **exit_plan,
    }


def screen_all_prime(batch_size: int = 100) -> tuple[list[dict], int]:
    stocks = fetch_prime_stocks()
    tickers = list(stocks.keys())
    total_scanned = len(tickers)
    print(f"Fetched {total_scanned} Prime stocks.")

    items: list[dict] = []
    for i in range(0, total_scanned, batch_size):
        batch = tickers[i : i + batch_size]
        try:
            df = yf.download(
                batch,
                period="1y",
                interval="1d",
                group_by="ticker",
                progress=False,
                auto_adjust=True,
                threads=True,
            )
            if df is None or df.empty:
                continue

            for ticker in batch:
                try:
                    if isinstance(df.columns, pd.MultiIndex):
                        if ticker not in df.columns.get_level_values(0):
                            continue
                        sub = df[ticker]
                    else:
                        sub = df

                    res = analyze_single_stock(ticker, stocks[ticker], sub["Close"], sub["Volume"])
                    if res:
                        items.append(res)
                except Exception:
                    continue
        except Exception as e:
            print(f"[BATCH SKIP] {i}: {e}")

        time.sleep(0.5)

    items.sort(key=lambda x: (x["score"], x["risk_reward"]), reverse=True)
    return items, total_scanned


if __name__ == "__main__":
    jst = timezone(timedelta(hours=9))
    updated_at = datetime.now(jst).strftime("%Y-%m-%d %H:%M JST")

    items, total_scanned = screen_all_prime(batch_size=100)

    payload = {
        "updated_at": updated_at,
        "total_scanned": total_scanned,
        "count": len(items),
        "items": items,
    }

    out_path = Path("docs/candidates.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Scanned {total_scanned} stocks -> Saved {len(items)} items to {out_path}")
    
