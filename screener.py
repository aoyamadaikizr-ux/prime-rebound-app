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
        "trailing_stop_price": trailing_stop_price,
        "upside_to_tp1_%": expected_upside_pct,
        "risk_to_stop_%": downside_risk_pct,
    }


def enrich_fundamentals(item: dict) -> dict:
    ticker = item["ticker"]
    dividend_yield = None
    per = None
    pbr = None
    earnings_soon = False
    earnings_date_str = ""

    try:
        t = yf.Ticker(ticker)
        info = t.info or {}

        dy = info.get("dividendYield")
        if isinstance(dy, (int, float)) and dy > 0:
            pct = dy * 100 if dy <= 0.25 else dy
            dividend_yield = round(float(pct), 2)

        pe = info.get("trailingPE") or info.get("forwardPE")
        if isinstance(pe, (int, float)) and 0 < pe < 500:
            per = round(float(pe), 1)

        pb = info.get("priceToBook")
        if isinstance(pb, (int, float)) and 0 < pb < 100:
            pbr = round(float(pb), 2)

        cal = t.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            dates = cal["Earnings Date"]
            if isinstance(dates, list) and len(dates) > 0:
                dt = pd.to_datetime(dates[0]).tz_localize(None)
                now = datetime.now().replace(tzinfo=None)
                diff_days = (dt - now).days
                earnings_date_str = dt.strftime("%Y-%m-%d")
                if -2 <= diff_days <= 14:
                    earnings_soon = True
    except Exception:
        pass

    long_bonus = 0.0
    if dividend_yield is not None and dividend_yield >= 3.0:
        long_bonus += 10.0
    if pbr is not None and pbr <= 1.2:
        long_bonus += 8.0
    if per is not None and 0 < per <= 15.0:
        long_bonus += 7.0

    item["dividend_yield_%"] = dividend_yield
    item["per"] = per
    item["pbr"] = pbr
    item["earnings_soon"] = earnings_soon
    item["earnings_date"] = earnings_date_str
    item["long_score"] = round(float(item.get("long_score", 0.0)) + long_bonus, 1)
    return item


def analyze_single_stock(ticker: str, info: dict[str, str], close: pd.Series, volume: pd.Series) -> dict | None:
    close = close.dropna()
    if len(close) < 60:
        return None
    volume = volume.reindex(close.index).fillna(0)

    ma25 = close.rolling(25).mean()
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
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
    ma50_val = float(ma50.iloc[-1]) if pd.notna(ma50.iloc[-1]) else ma25_val
    ma200_val = float(ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else ma50_val

    if high_120 <= 0 or low_120 <= 0 or prev_close <= 0:
        return None

    drawdown_120d = ((last_close - high_120) / high_120) * 100
    near_low_pct = ((last_close - low_120) / low_120) * 100
    daily_ret_pct = ((last_close - prev_close) / prev_close) * 100
    vol_ratio = float(volume.iloc[-1] / vol_ma20.iloc[-1]) if vol_ma20.iloc[-1] > 0 else 0.0
    ma200_dev_pct = round(((last_close - ma200_val) / ma200_val) * 100, 1) if ma200_val > 0 else 0.0

    avg_turnover = last_close * float(vol_ma20.iloc[-1])
    if avg_turnover < 100_000_000:
        return None

    sector = info["sector"]
    themes = TREND_SECTOR_THEMES.get(sector, [])
    is_trend = len(themes) > 0

    is_short_candidate = (
        (drawdown_120d <= -12.0)
        and (near_low_pct <= 10.0)
        and (min_rsi_5d <= 38.0)
        and (last_rsi > prev_rsi)
        and (daily_ret_pct > 0)
        and (vol_ratio >= 1.15)
    )

    above_ma200 = last_close >= ma200_val * 0.95
    above_ma50 = last_close >= ma50_val * 0.95
    long_pullback_rebound = (
        (drawdown_120d <= -8.0)
        and (last_rsi > prev_rsi)
        and (daily_ret_pct > 0)
        and (vol_ratio >= 1.0)
    )
    is_long_candidate = (avg_turnover >= 300_000_000) and (above_ma200 or long_pullback_rebound)

    if not (is_short_candidate or is_long_candidate):
        return None

    exit_plan = evaluate_exit_signal(
        last_close=last_close,
        prev_close=prev_close,
        high_120=high_120,
        low_120=low_120,
        ma25_val=ma25_val,
        rsi14=last_rsi,
        prev_rsi=prev_rsi,
    )

    long_tp_price = round(max(high_120 * 0.95, last_close * 1.15), 1)
    long_stop_price = round(min(low_120 * 0.95, last_close * 0.88), 1)
    long_upside_pct = round(((long_tp_price - last_close) / last_close) * 100, 1)
    long_risk_pct = round(((long_stop_price - last_close) / last_close) * 100, 1)

    rr_ratio = (
        round(exit_plan["upside_to_tp1_%"] / abs(exit_plan["risk_to_stop_%"]), 2)
        if exit_plan["risk_to_stop_%"] < 0
        else 0.0
    )

    rsi_score = max(0.0, (40.0 - last_rsi) * 1.2)
    vol_score = min(25.0, max(0.0, (vol_ratio - 1.0) * 15.0))
    trend_bonus = 15.0 if is_trend else 0.0
    rr_bonus = 10.0 if rr_ratio >= 1.5 else 0.0
    short_score = round(rsi_score + vol_score + trend_bonus + rr_bonus, 1)

    turnover_score = min(30.0, avg_turnover / 1_000_000_000 * 5.0)
    ma_score = (20.0 if above_ma200 else 0.0) + (15.0 if above_ma50 else 0.0)
    rebound_score = 15.0 if (last_rsi > prev_rsi and daily_ret_pct > 0) else 0.0
    long_score = round(turnover_score + ma_score + rebound_score + trend_bonus, 1)

    min_cost_100 = int(round(last_close * 100))

    return {
        "score": short_score,
        "short_score": short_score,
        "long_score": long_score,
        "is_short": is_short_candidate,
        "is_long": is_long_candidate,
        "code": info["code"],
        "name": info["name"],
        "ticker": ticker,
        "sector": sector,
        "is_trend": is_trend,
        "themes": " / ".join(themes) if themes else "その他",
        "close": round(last_close, 1),
        "cost_100": min_cost_100,
        "daily_chg_pct": round(daily_ret_pct, 2),
        "drawdown_120d_pct": round(drawdown_120d, 1),
        "ma200_dev_pct": ma200_dev_pct,
        "rsi14": round(last_rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "risk_reward": rr_ratio,
        "long_tp_price": long_tp_price,
        "long_stop_price": long_stop_price,
        "long_upside_%": long_upside_pct,
        "long_risk_%": long_risk_pct,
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

    enriched: list[dict] = []
    for item in items[:80]:
        enriched.append(enrich_fundamentals(item))
        time.sleep(0.15)
    enriched.extend(items[80:])

    enriched.sort(key=lambda x: (x["short_score"], x["long_score"]), reverse=True)
    return enriched, total_scanned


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
    print(f"Wrote {out_path.resolve()} exists={out_path.exists()} size={out_path.stat().st_size if out_path.exists() else 0}")
