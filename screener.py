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
            "name
