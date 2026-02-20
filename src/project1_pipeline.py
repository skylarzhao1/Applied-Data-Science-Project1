from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd



try:
    import yfinance as yf 
except Exception:  
    yf = None  

try:
    from pandas_datareader.data import DataReader  
except Exception:  
    DataReader = None 


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TABLE_DIR = REPORTS_DIR / "tables"


DISALLOWED_FINANCE_COLS = [
    "Bankruptcy Rate (%)",
    "Mergers & Acquisitions Deals",
    "Venture Capital Funding (Billion USD)",
]


MARKET_TICKERS_REQUIRED = ["DX-Y.NYB", "TLT", "^VIX", "^IXIC"]


def _ensure_dirs() -> None:
    for d in [RAW_DIR, PROCESSED_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _safe_to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _winsorize(s: pd.Series, p_low: float = 0.01, p_high: float = 0.99) -> pd.Series:
    if s.dropna().empty:
        return s
    lo = s.quantile(p_low)
    hi = s.quantile(p_high)
    return s.clip(lower=lo, upper=hi)


def _read_finance_csv(src_path: Path) -> pd.DataFrame:
    df = pd.read_csv(src_path)

    # Types / formatting
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Stock Index"] = df["Stock Index"].astype(str).str.strip()

    # Normalize some label variants (light-touch)
    df["Stock Index"] = df["Stock Index"].replace(
        {
            "S&P500": "S&P 500",
            "SP500": "S&P 500",
            "DowJones": "Dow Jones",
        }
    )

    # Coerce numeric columns
    for c in df.columns:
        if c in ["Date", "Stock Index"]:
            continue
        df[c] = _safe_to_numeric(df[c])

    # Drop disallowed columns
    drop_cols = [c for c in DISALLOWED_FINANCE_COLS if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Remove duplicates
    df = df.drop_duplicates(subset=["Date", "Stock Index"], keep="first")

    # Basic outlier handling (winsorize key volatile columns)
    for c in ["Open Price", "Close Price", "Daily High", "Daily Low", "Trading Volume"]:
        if c in df.columns:
            df[c] = _winsorize(df[c])

    # Missing value handling: time-series ffill/bfill within index, then median
    df = df.sort_values(["Stock Index", "Date"])
    numeric_cols = [c for c in df.columns if c not in ["Date", "Stock Index"]]
    df[numeric_cols] = (
        df.groupby("Stock Index")[numeric_cols].apply(lambda g: g.ffill().bfill()).reset_index(level=0, drop=True)
    )
    for c in numeric_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    return df


def _read_market_data_csv(src_path: Path) -> pd.DataFrame:
    """
    market_data.csv is a Yahoo-style wide export with two header rows:
    row0: Price field (Close/High/Low/Open/Volume)
    row1: Ticker
    row2: 'Date' as the index label row (not data)
    """
    df = pd.read_csv(src_path, header=[0, 1], index_col=0)
    df.index.name = "Date"

    # The file includes a literal row with index 'Date' and empty values — drop it.
    if "Date" in df.index.astype(str):
        df = df.loc[df.index.astype(str) != "Date"].copy()

    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()].sort_index()

    # Normalize field level names
    df.columns = pd.MultiIndex.from_tuples(
        [(str(a).strip(), str(b).strip()) for a, b in df.columns.to_list()], names=["Field", "Ticker"]
    )

    # Long format: Date, Ticker, OHLCV...
    out = (
        df.stack(level="Ticker")
        .rename_axis(index=["Date", "Ticker"])
        .reset_index()
    )
    # Make numeric
    for c in out.columns:
        if c in ["Date", "Ticker"]:
            continue
        out[c] = _safe_to_numeric(out[c])
    return out


def _download_yahoo_ohlcv(ticker: str, start: str, end: str, cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        return df.dropna(subset=["Date"]).sort_values("Date")

    if yf is None:
        raise RuntimeError("yfinance is not available; install requirements.txt")

    data = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if data.empty:
        raise RuntimeError(f"yfinance returned empty data for {ticker}")

    data = data.rename_axis("Date").reset_index()
    # Standardize to OHLCV columns
    keep = ["Date", "Open", "High", "Low", "Close", "Volume"]
    data = data[[c for c in keep if c in data.columns]].copy()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in data.columns:
            data[c] = pd.to_numeric(data[c], errors="coerce")
    if "Close" in data.columns and data["Close"].dropna().empty:
        raise RuntimeError(f"yfinance returned non-numeric Close for {ticker}")
    data["Ticker"] = ticker
    data.to_csv(cache_path, index=False)
    return data


@dataclass(frozen=True)
class FredSeries:
    name: str
    fred_id: str
    frequency: str  # "D" daily, "M" monthly, "Q" quarterly
    transform: str  # "level" | "yoy_pct" | "qoq_pct"


FRED_SERIES: list[FredSeries] = [
    # GDP growth (quarterly, percent change)
    FredSeries(name="GDP Growth (%)", fred_id="A191RL1Q225SBEA", frequency="Q", transform="level"),
    # Inflation (CPI YoY %)
    FredSeries(name="Inflation Rate (%)", fred_id="CPIAUCSL", frequency="M", transform="yoy_pct"),
    # Unemployment rate (%)
    FredSeries(name="Unemployment Rate (%)", fred_id="UNRATE", frequency="M", transform="level"),
    # Policy rate (%)
    FredSeries(name="Interest Rate (%)", fred_id="FEDFUNDS", frequency="M", transform="level"),
    # Consumer sentiment index (proxy for consumer confidence)
    FredSeries(name="Consumer Confidence Index", fred_id="UMCSENT", frequency="M", transform="level"),
    # Government debt level (Millions of Dollars)
    FredSeries(name="Government Debt (Millions USD)", fred_id="GFDEBTN", frequency="Q", transform="level"),
    # Corporate profits (Billions of Dollars)
    FredSeries(name="Corporate Profits (Billions USD)", fred_id="CP", frequency="Q", transform="level"),
]


def _download_fred_macro(start: str, end: str) -> pd.DataFrame:
    """
    Download macro series from FRED via pandas-datareader, then upsample to daily by forward-fill.
    This is a standard approach when mixing low-frequency macro with daily market data.
    """
    if DataReader is None:
        raise RuntimeError("pandas-datareader is not available; install requirements.txt")

    idx_daily = pd.date_range(start=start, end=end, freq="D")
    out = pd.DataFrame(index=idx_daily)
    out.index.name = "Date"

    for s in FRED_SERIES:
        raw = DataReader(s.fred_id, "fred", start, end)  # type: ignore[misc]
        raw = raw.rename(columns={s.fred_id: s.name}).copy()
        raw.index = pd.to_datetime(raw.index)

        if s.transform == "yoy_pct":
            raw[s.name] = raw[s.name].pct_change(12) * 100.0
        elif s.transform == "qoq_pct":
            raw[s.name] = raw[s.name].pct_change(1) * 100.0
        elif s.transform == "level":
            pass
        else:
            raise ValueError(f"Unknown transform: {s.transform}")

        # Upsample to daily, forward-fill
        raw = raw.reindex(idx_daily).ffill()
        out[s.name] = raw[s.name]

    # Fill any remaining gaps at the start
    out = out.ffill().bfill()
    return out.reset_index()


def _build_fx_from_yahoo(start: str, end: str) -> pd.DataFrame:
    """
    Build USD/EUR and USD/JPY using Yahoo FX symbols:
    - EURUSD=X is USD per 1 EUR
    - USDJPY=X is JPY per 1 USD
    We need:
    - USD/EUR = 1 / (EURUSD=X)
    - USD/JPY = USDJPY=X
    """
    if yf is None:
        raise RuntimeError("yfinance is not available; install requirements.txt")

    eurusd_raw = yf.download("EURUSD=X", start=start, end=end, progress=False)
    usdjpy_raw = yf.download("USDJPY=X", start=start, end=end, progress=False)
    if eurusd_raw is None or eurusd_raw.empty or "Close" not in eurusd_raw.columns:
        raise RuntimeError("Failed to download EURUSD=X Close from Yahoo Finance")
    if usdjpy_raw is None or usdjpy_raw.empty or "Close" not in usdjpy_raw.columns:
        raise RuntimeError("Failed to download USDJPY=X Close from Yahoo Finance")

    eurusd = eurusd_raw[["Close"]].rename(columns={"Close": "EURUSD"}).copy()
    usdjpy = usdjpy_raw[["Close"]].rename(columns={"Close": "USDJPY"}).copy()
    eurusd["EURUSD"] = pd.to_numeric(eurusd["EURUSD"], errors="coerce")
    usdjpy["USDJPY"] = pd.to_numeric(usdjpy["USDJPY"], errors="coerce")
    if eurusd["EURUSD"].dropna().empty or usdjpy["USDJPY"].dropna().empty:
        raise RuntimeError("Downloaded FX series are non-numeric or all-missing")

    fx = eurusd.join(usdjpy, how="outer").rename_axis("Date").reset_index()
    fx["Forex USD/EUR"] = 1.0 / fx["EURUSD"]
    fx["Forex USD/JPY"] = fx["USDJPY"]
    fx = fx.drop(columns=["EURUSD", "USDJPY"])

    # Clean
    fx["Date"] = pd.to_datetime(fx["Date"], errors="coerce")
    fx = fx.dropna(subset=["Date"]).sort_values("Date")
    fx[["Forex USD/EUR", "Forex USD/JPY"]] = fx[["Forex USD/EUR", "Forex USD/JPY"]].ffill().bfill()
    return fx


def _engineer_market_features(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Input: long format with columns Date, Ticker, Open/High/Low/Close/Volume
    Output: long format with engineered features appended.
    """
    df = df_long.copy()
    df = df.sort_values(["Ticker", "Date"])

    # Ensure OHLCV are numeric (robust to CSV/object dtypes)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Core engineered features
    df["ret_close_1d"] = df.groupby("Ticker")["Close"].pct_change()
    df["log_ret_close_1d"] = np.log(df["Close"]).groupby(df["Ticker"]).diff()
    df["intraday_ret"] = (df["Close"] / df["Open"]) - 1.0
    df["hl_spread"] = (df["High"] - df["Low"]) / df["Close"]
    df["oc_spread"] = (df["Close"] - df["Open"]) / df["Open"]

    # Rolling volatility (21 trading days approx.)
    df["vol_21d"] = df.groupby("Ticker")["log_ret_close_1d"].rolling(21).std().reset_index(level=0, drop=True)

    # Volume stabilization
    if "Volume" in df.columns:
        df["Volume"] = df.groupby("Ticker")["Volume"].transform(lambda s: _winsorize(s, 0.01, 0.99))
        df["log_volume"] = np.log1p(df["Volume"])

    # Missing handling after feature creation
    num_cols = [c for c in df.columns if c not in ["Date", "Ticker"]]
    df[num_cols] = df.groupby("Ticker")[num_cols].apply(lambda g: g.ffill().bfill()).reset_index(level=0, drop=True)

    return df


def _plot_eda(finance_clean: pd.DataFrame, market_wide: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")

    # Finance dataset: distribution of Close Price by index
    if {"Close Price", "Stock Index"}.issubset(finance_clean.columns):
        plt.figure(figsize=(10, 4))
        sns.histplot(data=finance_clean, x="Close Price", hue="Stock Index", element="step", stat="density", common_norm=False)
        plt.title("finance_economics_dataset: Close Price distribution by Stock Index")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "finance_close_price_distribution.png", dpi=150)
        plt.close()

    # (1) Trend: Close Price over time (faceted by Stock Index)
    if {"Date", "Close Price", "Stock Index"}.issubset(finance_clean.columns):
        tmp = finance_clean[["Date", "Stock Index", "Close Price"]].dropna().sort_values(["Stock Index", "Date"])
        # Rolling mean helps readability for dense daily lines
        tmp["Close Price (30D MA)"] = (
            tmp.groupby("Stock Index")["Close Price"]
            .transform(lambda s: s.rolling(30, min_periods=10).mean())
        )
        g = sns.relplot(
            data=tmp,
            x="Date",
            y="Close Price (30D MA)",
            col="Stock Index",
            col_wrap=3,
            kind="line",
            height=3.0,
            aspect=1.4,
        )
        g.set_titles("{col_name}")
        g.fig.suptitle("finance_economics_dataset: Close Price trend (30D moving average)", y=1.03)
        g.set_xlabels("Date")
        g.set_ylabels("Close Price")
        g.fig.tight_layout()
        g.fig.savefig(FIG_DIR / "finance_close_price_trend_by_index.png", dpi=150)
        plt.close(g.fig)

    # (3) Anomaly: Trading Volume time series + top 1% extreme points
    if {"Date", "Trading Volume", "Stock Index"}.issubset(finance_clean.columns):
        import matplotlib.dates as mdates
        from matplotlib.dates import DateFormatter

        tmp = finance_clean[["Date", "Stock Index", "Trading Volume"]].dropna().sort_values(["Stock Index", "Date"])
        indices = tmp["Stock Index"].unique().tolist()
        fig, axes = plt.subplots(len(indices), 1, figsize=(12, 3.0 * max(1, len(indices))), sharex=True)
        if len(indices) == 1:
            axes = [axes]

        for ax, idx in zip(axes, indices):
            sub = tmp[tmp["Stock Index"] == idx].copy()
            # Smooth by aggregating to monthly frequency
            sub_q = (
                sub.set_index("Date")["Trading Volume"]
                .resample("M")
                .mean()
                .dropna()
                .to_frame("Trading Volume")
                .reset_index()
            )
            q99 = sub_q["Trading Volume"].quantile(0.99)
            sub_q["is_top1pct"] = sub_q["Trading Volume"] >= q99

            ax.plot(sub_q["Date"], sub_q["Trading Volume"], linewidth=1.4, alpha=0.9)
            ax.scatter(
                sub_q.loc[sub_q["is_top1pct"], "Date"],
                sub_q.loc[sub_q["is_top1pct"], "Trading Volume"],
                color="crimson",
                s=18,
                alpha=0.9,
                label="Top 1% volume",
            )
            ax.set_title(f"{idx}: Trading Volume (Monthly mean) with top 1% extremes highlighted")
            ax.set_ylabel("Volume")
            ax.legend(loc="upper right", fontsize=9, frameon=True)
            # Show years only on the x-axis (major ticks each year)
            ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
            ax.xaxis.set_major_formatter(DateFormatter("%Y"))
        axes[-1].set_xlabel("Date")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "finance_trading_volume_anomalies_top1pct.png", dpi=150)
        plt.close(fig)

    # (4) Relationship: macro vs market (scatter + regression) colored by Stock Index
    # Example 1: Interest Rate vs Close Price
    if {"Interest Rate (%)", "Close Price", "Stock Index"}.issubset(finance_clean.columns):
        tmp = finance_clean[["Interest Rate (%)", "Close Price", "Stock Index"]].dropna()
        plt.figure(figsize=(8, 5))
        sns.scatterplot(
            data=tmp,
            x="Interest Rate (%)",
            y="Close Price",
            hue="Stock Index",
            alpha=0.25,
            s=18,
            linewidth=0,
        )
        sns.regplot(
            data=tmp,
            x="Interest Rate (%)",
            y="Close Price",
            scatter=False,
            color="black",
            line_kws={"linewidth": 2, "alpha": 0.8},
        )
        plt.title("finance_economics_dataset: Interest Rate (%) vs Close Price")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "finance_interest_rate_vs_close_price.png", dpi=150)
        plt.close()

    # Example 2: Inflation vs Close Price
    if {"Inflation Rate (%)", "Close Price", "Stock Index"}.issubset(finance_clean.columns):
        tmp = finance_clean[["Inflation Rate (%)", "Close Price", "Stock Index"]].dropna()
        plt.figure(figsize=(8, 5))
        sns.scatterplot(
            data=tmp,
            x="Inflation Rate (%)",
            y="Close Price",
            hue="Stock Index",
            alpha=0.25,
            s=18,
            linewidth=0,
        )
        sns.regplot(
            data=tmp,
            x="Inflation Rate (%)",
            y="Close Price",
            scatter=False,
            color="black",
            line_kws={"linewidth": 2, "alpha": 0.8},
        )
        plt.title("finance_economics_dataset: Inflation Rate (%) vs Close Price")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "finance_inflation_vs_close_price.png", dpi=150)
        plt.close()

    # (5) Focused correlation heatmap: allowed macro/FX/price variables only
    allowed_finance_corr_cols = [
        "Open Price",
        "Close Price",
        "Daily High",
        "Daily Low",
        "Trading Volume",
        "Forex USD/EUR",
        "Forex USD/JPY",
        "GDP Growth (%)",
        "Inflation Rate (%)",
        "Unemployment Rate (%)",
        "Interest Rate (%)",
        "Consumer Confidence Index",
        "Government Debt (Billion USD)",
        "Corporate Profits (Billion USD)",
    ]
    corr_cols = [c for c in allowed_finance_corr_cols if c in finance_clean.columns]
    if len(corr_cols) >= 5:
        corr = finance_clean[corr_cols].corr(numeric_only=True)
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.3)
        plt.title("finance_economics_dataset: Focused correlation heatmap (allowed variables)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "finance_focused_corr_heatmap.png", dpi=150)
        plt.close()

    # Market dataset: time series of Close for key tickers
    # Plot 1: raw Close levels (kept for reference; scale differences can hide movement)
    plt.figure(figsize=(12, 5))
    close_cols = [c for c in market_wide.columns if c.endswith("_Close")]
    for t in close_cols[:6]:
        plt.plot(market_wide["Date"], market_wide[t], label=t.replace("_Close", ""))
    plt.legend(ncol=2, fontsize=9)
    plt.title("Market tickers: Close price levels (selected; raw)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "market_close_timeseries.png", dpi=150)
    plt.close()

    # Plot 2: standardized Close (rebased to 100) to make tickers comparable on one axis
    preferred = ["DX-Y.NYB_Close", "TLT_Close", "^VIX_Close", "^IXIC_Close"]
    selected = [c for c in preferred if c in market_wide.columns]
    if len(selected) >= 2:
        tmp = market_wide[["Date"] + selected].dropna().sort_values("Date").copy()
        for c in selected:
            first = tmp[c].iloc[0]
            tmp[c] = (tmp[c] / first) * 100.0

        plt.figure(figsize=(12, 5))
        for c in selected:
            plt.plot(tmp["Date"], tmp[c], label=c.replace("_Close", ""))
        plt.legend(ncol=2, fontsize=9)
        plt.title("Market tickers: Close indexed to 100 (standardized)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "market_close_indexed_100.png", dpi=150)
        plt.close()

    # Correlation heatmap (market+macro)
    numeric = market_wide.select_dtypes(include=[np.number])
    if numeric.shape[1] >= 5:
        corr = numeric.corr(numeric_only=True)
        plt.figure(figsize=(12, 9))
        sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.2)
        plt.title("Correlation heatmap (market + FX + macro + engineered features)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "market_macro_corr_heatmap.png", dpi=150)
        plt.close()

    # (8) Typical relationships (scatter + regression) in market data
    # ^VIX_Close vs ^IXIC_ret_close_1d
    if {"^VIX_Close", "^IXIC_ret_close_1d"}.issubset(market_wide.columns):
        tmp = market_wide[["^VIX_Close", "^IXIC_ret_close_1d"]].dropna()
        if not tmp.empty:
            plt.figure(figsize=(7.5, 5))
            sns.scatterplot(data=tmp, x="^VIX_Close", y="^IXIC_ret_close_1d", alpha=0.25, s=18, linewidth=0)
            sns.regplot(
                data=tmp,
                x="^VIX_Close",
                y="^IXIC_ret_close_1d",
                scatter=False,
                color="black",
                line_kws={"linewidth": 2, "alpha": 0.8},
            )
            plt.title("^VIX Close vs ^IXIC 1D return")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "market_vix_close_vs_ixic_return.png", dpi=150)
            plt.close()

    # DX-Y.NYB_ret_close_1d vs TLT_ret_close_1d
    if {"DX-Y.NYB_ret_close_1d", "TLT_ret_close_1d"}.issubset(market_wide.columns):
        tmp = market_wide[["DX-Y.NYB_ret_close_1d", "TLT_ret_close_1d"]].dropna()
        if not tmp.empty:
            plt.figure(figsize=(7.5, 5))
            sns.scatterplot(data=tmp, x="DX-Y.NYB_ret_close_1d", y="TLT_ret_close_1d", alpha=0.25, s=18, linewidth=0)
            sns.regplot(
                data=tmp,
                x="DX-Y.NYB_ret_close_1d",
                y="TLT_ret_close_1d",
                scatter=False,
                color="black",
                line_kws={"linewidth": 2, "alpha": 0.8},
            )
            plt.title("DX-Y.NYB 1D return vs TLT 1D return")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "market_dxy_return_vs_tlt_return.png", dpi=150)
            plt.close()

def _export_summary_tables(
    finance_clean: pd.DataFrame,
    market_wide: pd.DataFrame,
    finance_raw: pd.DataFrame | None = None,
) -> None:
    """
    Export compact summary statistics + missing-rate tables to reports/tables/
    for direct inclusion in Overleaf via \\input{...}.
    """
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    percentiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]

    def _describe_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        cols = [c for c in cols if c in df.columns]
        if not cols:
            return pd.DataFrame()
        desc = df[cols].describe(percentiles=percentiles).T
        # add skew/kurtosis (heavy tails are common in finance)
        desc["skew"] = df[cols].skew(numeric_only=True)
        desc["kurtosis"] = df[cols].kurt(numeric_only=True)
        # keep only common summary-stat columns + richer quantiles
        keep = ["count", "mean", "std", "min", "1%", "5%", "25%", "50%", "75%", "95%", "99%", "max", "skew", "kurtosis"]
        desc = desc[[c for c in keep if c in desc.columns]]
        return desc

    def _grouped_summary(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
        """
        Grouped summary for one variable with compact but informative stats:
        count/mean/std/min/q01/q05/median/q95/q99/max/IQR/skew/kurtosis
        """
        if group_col not in df.columns or value_col not in df.columns:
            return pd.DataFrame()
        g = df[[group_col, value_col]].dropna().groupby(group_col)[value_col]
        out = pd.DataFrame(
            {
                "count": g.count(),
                "mean": g.mean(),
                "std": g.std(),
                "min": g.min(),
                "q01": g.quantile(0.01),
                "q05": g.quantile(0.05),
                "median": g.quantile(0.50),
                "q95": g.quantile(0.95),
                "q99": g.quantile(0.99),
                "max": g.max(),
            }
        )
        out["IQR"] = out["q95"] - out["q05"]
        # distribution shape
        out["skew"] = g.apply(lambda s: s.skew())
        out["kurtosis"] = g.apply(lambda s: s.kurt())
        return out

    def _winsor_impact(raw_df: pd.DataFrame, clean_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """
        Compare key quantiles before vs after winsorization/cleaning.
        """
        cols = [c for c in cols if c in raw_df.columns and c in clean_df.columns]
        if not cols:
            return pd.DataFrame()

        def _q(df: pd.DataFrame) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "min": df[cols].min(numeric_only=True),
                    "p01": df[cols].quantile(0.01, numeric_only=True),
                    "p99": df[cols].quantile(0.99, numeric_only=True),
                    "max": df[cols].max(numeric_only=True),
                }
            )

        raw_q = _q(raw_df).add_prefix("raw_")
        clean_q = _q(clean_df).add_prefix("clean_")
        out = raw_q.join(clean_q, how="outer")
        return out

    def _missing_table(df: pd.DataFrame, cols: list[str], top_k: int = 20) -> pd.DataFrame:
        cols = [c for c in cols if c in df.columns]
        if not cols:
            return pd.DataFrame()
        miss = df[cols].isna().mean().sort_values(ascending=False)
        out = pd.DataFrame({"missing_rate": miss}).head(top_k)
        return out

    def _save(df: pd.DataFrame, stem: str) -> None:
        if df is None or df.empty:
            return
        csv_path = TABLE_DIR / f"{stem}.csv"
        tex_path = TABLE_DIR / f"{stem}.tex"
        df.to_csv(csv_path)
        # to_latex for Overleaf; keep it simple and readable.
        # Some pandas installs route to Styler which needs Jinja2; fall back gracefully.
        try:
            tex = df.to_latex(
                index=True,
                escape=False,
                float_format=lambda x: f"{x:.4f}",
                caption=None,
                label=None,
            )
            tex_path.write_text(tex, encoding="utf-8")
        except Exception as e:  # pragma: no cover
            _log(f"WARNING: failed to write LaTeX table for {stem}: {e}")

    # Finance: use allowed variables only (same set as focused correlation)
    finance_cols = [
        "Open Price",
        "Close Price",
        "Daily High",
        "Daily Low",
        "Trading Volume",
        "Forex USD/EUR",
        "Forex USD/JPY",
        "GDP Growth (%)",
        "Inflation Rate (%)",
        "Unemployment Rate (%)",
        "Interest Rate (%)",
        "Consumer Confidence Index",
        "Government Debt (Billion USD)",
        "Corporate Profits (Billion USD)",
        "Crude Oil Price (USD per Barrel)",
        "Gold Price (USD per Ounce)",
        "Real Estate Index",
        "Retail Sales (Billion USD)",
        "Consumer Spending (Billion USD)",
    ]
    _save(_describe_table(finance_clean, finance_cols), "summary_finance_allowed_variables")
    _save(_missing_table(finance_clean, finance_cols, top_k=20), "missing_finance_allowed_variables_top20")

    # Finance: grouped summary (by Stock Index) for key variables
    _save(_grouped_summary(finance_clean, "Stock Index", "Close Price"), "summary_finance_close_by_index")
    _save(_grouped_summary(finance_clean, "Stock Index", "Trading Volume"), "summary_finance_volume_by_index")

    # Finance: winsorization impact (raw vs cleaned) for key columns
    if finance_raw is not None and not finance_raw.empty:
        raw = finance_raw.copy()
        # minimal normalization to make raw quantiles comparable
        if "Date" in raw.columns:
            raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        if "Stock Index" in raw.columns:
            raw["Stock Index"] = raw["Stock Index"].astype(str).str.strip()
        for c in raw.columns:
            if c in ["Date", "Stock Index"]:
                continue
            raw[c] = pd.to_numeric(raw[c], errors="coerce")

        win_cols = [c for c in ["Open Price", "Close Price", "Daily High", "Daily Low", "Trading Volume"] if c in finance_clean.columns]
        _save(_winsor_impact(raw, finance_clean, win_cols), "winsorization_impact_finance_key_cols")

    # Market: key market + engineered + macro features (keep compact)
    market_cols = [
        "DX-Y.NYB_Close",
        "TLT_Close",
        "^VIX_Close",
        "^IXIC_Close",
        "DX-Y.NYB_ret_close_1d",
        "TLT_ret_close_1d",
        "^VIX_ret_close_1d",
        "^IXIC_ret_close_1d",
        "DX-Y.NYB_vol_21d",
        "TLT_vol_21d",
        "^VIX_vol_21d",
        "^IXIC_vol_21d",
        "DX-Y.NYB_log_volume",
        "TLT_log_volume",
        "^VIX_log_volume",
        "^IXIC_log_volume",
        "Forex USD/EUR",
        "Forex USD/JPY",
        "GDP Growth (%)",
        "Inflation Rate (%)",
        "Unemployment Rate (%)",
        "Interest Rate (%)",
        "Consumer Confidence Index",
        "Government Debt (Millions USD)",
        "Corporate Profits (Billions USD)",
        "dow",
        "month",
    ]
    _save(_describe_table(market_wide, market_cols), "summary_market_key_features")
    _save(_missing_table(market_wide, market_cols, top_k=20), "missing_market_key_features_top20")


def _to_wide_market_table(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long ticker table into a single wide table keyed by Date:
    columns like ^VIX_Close, TLT_Volume, etc.
    """
    df = df_long.copy()
    df["Ticker"] = df["Ticker"].astype(str)
    value_cols = [c for c in df.columns if c not in ["Date", "Ticker"]]

    wide = df.pivot_table(index="Date", columns="Ticker", values=value_cols, aggfunc="first")
    # Flatten MultiIndex columns: (field, ticker) -> {ticker}_{field}
    wide.columns = [f"{ticker}_{field}" for field, ticker in wide.columns.to_list()]
    wide = wide.sort_index().reset_index()
    return wide


def main() -> int:
    _ensure_dirs()
    # Make matplotlib/font cache writable inside the repo (helps on locked-down environments)
    os.environ.setdefault("MPLCONFIGDIR", str(DATA_DIR / ".mplconfig"))
    os.environ.setdefault("XDG_CACHE_HOME", str(DATA_DIR / ".cache"))
    (DATA_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".cache").mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # --- Data Acquisition (multi-source) ---
    finance_src = PROJECT_ROOT / "finance_economics_dataset.csv"
    market_src = PROJECT_ROOT / "market_data.csv"
    if not finance_src.exists() or not market_src.exists():
        raise FileNotFoundError("Expected finance_economics_dataset.csv and market_data.csv in project root.")

    # Copy raw snapshots (reproducibility)
    (RAW_DIR / finance_src.name).write_bytes(finance_src.read_bytes())
    (RAW_DIR / market_src.name).write_bytes(market_src.read_bytes())

    # --- Cleaning: finance dataset (with disallowed daily fields removed) ---
    _log("Reading + cleaning finance_economics_dataset.csv ...")
    finance_clean = _read_finance_csv(finance_src)
    finance_clean.to_csv(PROCESSED_DIR / "finance_panel_clean.csv", index=False)

    # --- Market dataset (Yahoo export) ---
    _log("Reading + cleaning market_data.csv ...")
    market_long = _read_market_data_csv(market_src)

    # Market date range (for acquisitions)
    start = str(market_long["Date"].min().date())
    end = str((market_long["Date"].max() + pd.Timedelta(days=1)).date())
    _log(f"Market date range detected: {start} to {end} (end exclusive)")

    # Ensure ^IXIC is available (download + cache)
    ixic_cache = RAW_DIR / "yahoo_^IXIC.csv"
    if "^IXIC" not in set(market_long["Ticker"].unique()):
        _log("Acquiring missing ^IXIC from Yahoo Finance via yfinance (cached in data/raw/) ...")
        try:
            ixic = _download_yahoo_ohlcv("^IXIC", start=start, end=end, cache_path=ixic_cache)
            ixic = ixic.rename(
                columns={"Open": "Open", "High": "High", "Low": "Low", "Close": "Close", "Volume": "Volume"}
            )
            ixic = ixic[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]]
            market_long = pd.concat([market_long, ixic], ignore_index=True)
        except Exception as e:  # pragma: no cover
            _log(f"WARNING: failed to download ^IXIC ({e}). Pipeline will continue without it.")

    # FX acquisition (USD/EUR and USD/JPY)
    _log("Acquiring FX (USD/EUR and USD/JPY) from Yahoo Finance via yfinance ...")
    fx_cache = RAW_DIR / "yahoo_fx_usd_pairs.csv"
    try:
        if fx_cache.exists():
            fx = pd.read_csv(fx_cache)
            fx["Date"] = pd.to_datetime(fx["Date"], errors="coerce")
            fx = fx.dropna(subset=["Date"]).sort_values("Date")
        else:
            fx = _build_fx_from_yahoo(start=start, end=end)
            fx.to_csv(fx_cache, index=False)
    except Exception as e:  # pragma: no cover
        _log(f"WARNING: failed to acquire FX from Yahoo ({e}). FX columns will be NaN.")
        fx = pd.DataFrame({"Date": pd.date_range(start=start, end=end, freq="D"), "Forex USD/EUR": np.nan, "Forex USD/JPY": np.nan})

    # Macro acquisition from FRED
    _log("Acquiring macro series from FRED via pandas-datareader ...")
    macro_cache = RAW_DIR / "fred_macro_daily.csv"
    try:
        if macro_cache.exists():
            macro = pd.read_csv(macro_cache)
            macro["Date"] = pd.to_datetime(macro["Date"], errors="coerce")
            macro = macro.dropna(subset=["Date"]).sort_values("Date")
        else:
            macro = _download_fred_macro(start=start, end=end)
            macro.to_csv(macro_cache, index=False)
    except Exception as e:  # pragma: no cover
        _log(f"WARNING: failed to acquire macro from FRED ({e}). Macro columns will be NaN.")
        macro = pd.DataFrame({"Date": pd.date_range(start=start, end=end, freq="D")})
        for s in FRED_SERIES:
            macro[s.name] = np.nan

    # --- Cleaning & feature engineering: market ---
    _log("Feature engineering on market tickers ...")
    # Keep only required tickers if present
    keep_tickers = [t for t in MARKET_TICKERS_REQUIRED if t in set(market_long["Ticker"].unique())]
    market_long = market_long[market_long["Ticker"].isin(keep_tickers)].copy()
    market_long = _engineer_market_features(market_long)

    market_wide = _to_wide_market_table(market_long)

    # Merge: add FX + macro
    market_wide["Date"] = pd.to_datetime(market_wide["Date"])
    fx["Date"] = pd.to_datetime(fx["Date"])
    macro["Date"] = pd.to_datetime(macro["Date"])

    final = market_wide.merge(fx, on="Date", how="left").merge(macro, on="Date", how="left")
    final = final.sort_values("Date")

    # Fill remaining missing (calendar mismatches)
    numeric_cols = final.select_dtypes(include=[np.number]).columns.tolist()
    final[numeric_cols] = final[numeric_cols].ffill().bfill()

    # Additional general-purpose features
    final["dow"] = final["Date"].dt.dayofweek
    final["month"] = final["Date"].dt.month

    # Save processed outputs
    _log("Saving processed datasets ...")
    final.to_csv(PROCESSED_DIR / "market_macro_features_daily.csv", index=False)
    final.to_parquet(PROCESSED_DIR / "market_macro_features_daily.parquet", index=False)

    # --- EDA ---
    _log("Generating EDA plots ...")
    _plot_eda(finance_clean=finance_clean, market_wide=final)

    _log("Exporting summary statistics tables (reports/tables) ...")
    # read raw finance for before/after winsorization comparison
    finance_raw = pd.read_csv(finance_src)
    _export_summary_tables(finance_clean=finance_clean, market_wide=final, finance_raw=finance_raw)

    _log("Done. Outputs written to data/processed and reports/figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

