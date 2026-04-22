"""Analyze the relationship between Bitcoin market sentiment and trader performance."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, ttest_ind


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
FEAR_GREED_FILE = BASE_DIR / "fear_greed_index.csv"
HISTORICAL_DATA_FILE = BASE_DIR / "historical_data.csv"
CLEANED_OUTPUT_FILE = BASE_DIR / "cleaned_data.csv"
DAILY_METRICS_OUTPUT_FILE = BASE_DIR / "daily_metrics.csv"

PLOT_FILES = {
    "avg_pnl_by_sentiment": BASE_DIR / "avg_pnl_by_sentiment.png",
    "pnl_distribution_by_sentiment": BASE_DIR / "pnl_distribution_by_sentiment.png",
    "sentiment_vs_daily_pnl": BASE_DIR / "sentiment_vs_daily_pnl.png",
    "correlation_heatmap": BASE_DIR / "correlation_heatmap.png",
}


def normalize_column_name(name: str) -> str:
    """Convert a column name to lowercase snake_case."""
    normalized = (
        str(name)
        .strip()
        .lower()
        .replace("%", "percent")
        .replace("/", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "")
        .replace(" ", "_")
    )
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the dataframe with normalized column names."""
    renamed = df.copy()
    renamed.columns = [normalize_column_name(col) for col in renamed.columns]
    return renamed


def find_first_existing(columns: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    """Find the first matching column from a list of candidates."""
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return None


def coerce_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Convert provided columns to numeric where possible."""
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file with defensive defaults."""
    return pd.read_csv(path, low_memory=False)


def load_and_prepare_sentiment(path: Path) -> pd.DataFrame:
    """Load and clean the sentiment dataset."""
    sentiment = normalize_columns(load_csv(path))

    date_col = find_first_existing(sentiment.columns, ["date", "timestamp", "time"])
    if date_col is None:
        raise ValueError("Sentiment file must contain a date-like column.")

    classification_col = find_first_existing(
        sentiment.columns,
        ["classification", "sentiment", "value_classification"],
    )
    if classification_col is None:
        raise ValueError("Sentiment file must contain a classification column.")

    sentiment["date"] = pd.to_datetime(sentiment[date_col], errors="coerce", utc=False)
    if sentiment["date"].isna().all() and "timestamp" in sentiment.columns:
        sentiment["date"] = pd.to_datetime(
            pd.to_numeric(sentiment["timestamp"], errors="coerce"),
            unit="s",
            errors="coerce",
            utc=False,
        )

    sentiment["classification"] = (
        sentiment[classification_col].astype(str).str.strip().str.lower()
    )
    sentiment["sentiment_label"] = sentiment["classification"].map(classify_sentiment_label)
    sentiment["sentiment_numeric"] = sentiment["sentiment_label"].map({"fear": 0, "greed": 1})
    sentiment["is_extreme_sentiment"] = sentiment["classification"].str.contains("extreme", na=False)
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.floor("D")

    numeric_candidates = find_first_existing(sentiment.columns, ["value", "index_value"])
    if numeric_candidates:
        sentiment[numeric_candidates] = pd.to_numeric(sentiment[numeric_candidates], errors="coerce")

    sentiment = sentiment.dropna(subset=["date"]).sort_values("date")
    sentiment = sentiment.drop_duplicates(subset=["date"], keep="last")

    keep_cols = ["date", "classification", "sentiment_label", "sentiment_numeric", "is_extreme_sentiment"]
    extra_value_col = find_first_existing(sentiment.columns, ["value", "index_value"])
    if extra_value_col:
        keep_cols.append(extra_value_col)

    return sentiment[keep_cols].reset_index(drop=True)


def classify_sentiment_label(raw_value: str) -> Optional[str]:
    """Collapse raw classifications into fear/greed labels when possible."""
    text = str(raw_value).strip().lower()
    if "fear" in text:
        return "fear"
    if "greed" in text:
        return "greed"
    return None


def load_and_prepare_trades(path: Path) -> pd.DataFrame:
    """Load and clean the trade dataset."""
    trades = normalize_columns(load_csv(path))

    column_mapping = {
        "account": ["account", "wallet", "trader", "user"],
        "symbol": ["symbol", "coin", "asset"],
        "execution_price": ["execution_price", "price", "fill_price"],
        "size": ["size", "size_tokens", "quantity", "qty"],
        "size_usd": ["size_usd", "notional", "notional_usd", "usd_size"],
        "side": ["side", "direction"],
        "time": ["time", "timestamp_ist", "timestamp", "datetime", "date_time"],
        "start_position": ["start_position", "position", "starting_position"],
        "event": ["event", "direction", "trade_type"],
        "closed_pnl": ["closed_pnl", "pnl", "realized_pnl"],
        "leverage": ["leverage", "lev"],
    }

    resolved_columns: Dict[str, Optional[str]] = {
        target: find_first_existing(trades.columns, candidates)
        for target, candidates in column_mapping.items()
    }

    if resolved_columns["time"] is None:
        raise ValueError("Trade file must contain a time-like column.")

    rename_map = {
        original: target
        for target, original in resolved_columns.items()
        if original is not None and original != target
    }
    trades = trades.rename(columns=rename_map)

    trades["time"] = pd.to_datetime(trades["time"], errors="coerce", dayfirst=True)
    trades["date"] = trades["time"].dt.floor("D")

    numeric_columns = ["execution_price", "size", "size_usd", "start_position", "closed_pnl", "leverage"]
    trades = coerce_numeric(trades, numeric_columns)

    if "account" not in trades.columns:
        trades["account"] = "unknown_account"
    if "symbol" not in trades.columns:
        trades["symbol"] = "unknown_symbol"
    if "side" not in trades.columns:
        trades["side"] = np.nan
    if "event" not in trades.columns:
        trades["event"] = np.nan
    if "closed_pnl" not in trades.columns:
        trades["closed_pnl"] = np.nan
    if "leverage" not in trades.columns:
        trades["leverage"] = np.nan

    trades["closed_pnl"] = trades["closed_pnl"].fillna(0.0)
    trades["side"] = trades["side"].astype(str).str.strip().str.lower()
    trades["event"] = trades["event"].astype(str).str.strip().str.lower()
    trades["account"] = trades["account"].astype(str).str.strip()
    trades["symbol"] = trades["symbol"].astype(str).str.strip()

    trades = trades.dropna(subset=["time", "date"]).sort_values("time").reset_index(drop=True)
    return trades


def merge_trades_with_sentiment(trades: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    """Merge trades with sentiment on date, falling back to nearest available date."""
    trades_with_id = trades.copy()
    trades_with_id["_row_id"] = np.arange(len(trades_with_id))

    exact = trades_with_id.merge(sentiment, on="date", how="left", suffixes=("", "_sentiment"))
    if not exact["classification"].isna().any():
        return exact.drop(columns="_row_id")

    trades_sorted = trades_with_id.sort_values(["date", "_row_id"])
    sentiment_sorted = sentiment.sort_values("date")
    nearest = pd.merge_asof(
        trades_sorted,
        sentiment_sorted,
        on="date",
        direction="nearest",
        tolerance=pd.Timedelta(days=3),
    )
    nearest = nearest.sort_values("_row_id").set_index("_row_id")
    exact = exact.set_index("_row_id")

    sentiment_columns = [column for column in sentiment.columns if column != "date"]
    for column in sentiment_columns:
        exact[column] = exact[column].combine_first(nearest[column])

    exact = exact.reset_index(drop=True)
    return exact


def aggregate_daily_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    """Create daily trader performance metrics."""
    daily = (
        merged.groupby("date", dropna=False)
        .agg(
            total_trades=("closed_pnl", "size"),
            total_pnl=("closed_pnl", "sum"),
            average_pnl_per_trade=("closed_pnl", "mean"),
            win_rate=("closed_pnl", lambda s: float((s > 0).mean()) if len(s) else np.nan),
            average_execution_price=("execution_price", "mean"),
            execution_price_volatility=("execution_price", "std"),
            average_leverage=("leverage", "mean"),
            average_trade_size=("size", "mean"),
            total_trade_size=("size", "sum"),
            unique_traders=("account", pd.Series.nunique),
            sentiment_numeric=("sentiment_numeric", "mean"),
            sentiment_label=("sentiment_label", lambda s: mode_or_nan(s)),
            classification=("classification", lambda s: mode_or_nan(s)),
            is_extreme_sentiment=("is_extreme_sentiment", "max"),
        )
        .reset_index()
        .sort_values("date")
    )

    daily["rolling_7d_avg_pnl"] = daily["total_pnl"].rolling(window=7, min_periods=1).mean()
    return daily


def mode_or_nan(values: pd.Series) -> Optional[str]:
    """Return the modal non-null string value."""
    cleaned = values.dropna()
    if cleaned.empty:
        return np.nan
    mode = cleaned.mode()
    if mode.empty:
        return cleaned.iloc[0]
    return mode.iloc[0]


def summarize_by_sentiment(daily: pd.DataFrame) -> pd.DataFrame:
    """Summarize daily performance grouped by binary sentiment labels."""
    filtered = daily[daily["sentiment_label"].isin(["fear", "greed"])].copy()
    if filtered.empty:
        return pd.DataFrame()

    summary = (
        filtered.groupby("sentiment_label")
        .agg(
            days=("date", "count"),
            avg_total_pnl=("total_pnl", "mean"),
            median_total_pnl=("total_pnl", "median"),
            avg_win_rate=("win_rate", "mean"),
            avg_trades=("total_trades", "mean"),
            avg_leverage=("average_leverage", "mean"),
            avg_price_volatility=("execution_price_volatility", "mean"),
        )
        .sort_index()
    )
    return summary


def compute_correlations(daily: pd.DataFrame) -> pd.DataFrame:
    """Compute correlation statistics against sentiment."""
    records: List[Dict[str, float]] = []
    candidate_columns = ["total_pnl", "win_rate", "average_leverage", "total_trades"]
    filtered = daily[daily["sentiment_numeric"].isin([0, 1])].copy()

    for column in candidate_columns:
        subset = filtered[["sentiment_numeric", column]].dropna()
        if len(subset) >= 3 and subset[column].nunique() > 1:
            corr, p_value = pearsonr(subset["sentiment_numeric"], subset[column])
        else:
            corr, p_value = np.nan, np.nan
        records.append({"metric": column, "correlation": corr, "p_value": p_value})

    return pd.DataFrame(records)


def run_t_tests(daily: pd.DataFrame) -> pd.DataFrame:
    """Run Welch's t-tests for fear vs greed daily metrics."""
    filtered = daily[daily["sentiment_label"].isin(["fear", "greed"])].copy()
    metrics = ["total_pnl", "win_rate", "average_leverage", "total_trades"]
    records: List[Dict[str, float]] = []

    fear = filtered[filtered["sentiment_label"] == "fear"]
    greed = filtered[filtered["sentiment_label"] == "greed"]

    for metric in metrics:
        fear_values = fear[metric].dropna()
        greed_values = greed[metric].dropna()
        if len(fear_values) >= 2 and len(greed_values) >= 2:
            statistic, p_value = ttest_ind(fear_values, greed_values, equal_var=False, nan_policy="omit")
        else:
            statistic, p_value = np.nan, np.nan
        records.append(
            {
                "metric": metric,
                "fear_mean": fear_values.mean() if not fear_values.empty else np.nan,
                "greed_mean": greed_values.mean() if not greed_values.empty else np.nan,
                "t_statistic": statistic,
                "p_value": p_value,
            }
        )

    return pd.DataFrame(records)


def analyze_extreme_sentiment(daily: pd.DataFrame) -> pd.DataFrame:
    """Compare metrics during extreme vs non-extreme sentiment days."""
    if "is_extreme_sentiment" not in daily.columns:
        return pd.DataFrame()

    comparison = (
        daily.groupby("is_extreme_sentiment")
        .agg(
            days=("date", "count"),
            avg_total_pnl=("total_pnl", "mean"),
            avg_win_rate=("win_rate", "mean"),
            avg_trades=("total_trades", "mean"),
            avg_leverage=("average_leverage", "mean"),
        )
        .reset_index()
    )
    comparison["period_type"] = comparison["is_extreme_sentiment"].map(
        {True: "Extreme sentiment", False: "Non-extreme sentiment"}
    )
    return comparison[["period_type", "days", "avg_total_pnl", "avg_win_rate", "avg_trades", "avg_leverage"]]


def analyze_top_traders(merged: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Identify top traders and summarize their behavior across sentiment regimes."""
    if merged.empty or "account" not in merged.columns:
        return pd.DataFrame()

    trader_totals = (
        merged.groupby("account", dropna=False)["closed_pnl"].sum().sort_values(ascending=False).head(top_n)
    )
    if trader_totals.empty:
        return pd.DataFrame()

    top_accounts = trader_totals.index.tolist()
    top_df = merged[merged["account"].isin(top_accounts)].copy()
    top_df = top_df[top_df["sentiment_label"].isin(["fear", "greed"])]

    summary = (
        top_df.groupby(["account", "sentiment_label"])
        .agg(
            total_pnl=("closed_pnl", "sum"),
            average_pnl=("closed_pnl", "mean"),
            trades=("closed_pnl", "size"),
            win_rate=("closed_pnl", lambda s: float((s > 0).mean()) if len(s) else np.nan),
            average_leverage=("leverage", "mean"),
        )
        .reset_index()
        .sort_values(["account", "sentiment_label"])
    )
    return summary


def plot_avg_pnl_by_sentiment(daily: pd.DataFrame, output_path: Path) -> None:
    """Create a bar plot of average daily PnL by sentiment."""
    plot_df = daily[daily["sentiment_label"].isin(["fear", "greed"])].copy()
    if plot_df.empty:
        return

    plt.figure(figsize=(8, 5))
    sns.barplot(data=plot_df, x="sentiment_label", y="total_pnl", estimator=np.mean, errorbar="sd")
    plt.title("Average Daily PnL by Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Average Daily PnL")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_pnl_distribution(daily: pd.DataFrame, output_path: Path) -> None:
    """Create a box plot of daily PnL distribution by sentiment."""
    plot_df = daily[daily["sentiment_label"].isin(["fear", "greed"])].copy()
    if plot_df.empty:
        return

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=plot_df, x="sentiment_label", y="total_pnl")
    plt.title("Daily PnL Distribution by Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Daily PnL")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_sentiment_vs_pnl(daily: pd.DataFrame, output_path: Path) -> None:
    """Create a line plot of sentiment and daily PnL over time."""
    plot_df = daily.dropna(subset=["date", "total_pnl"]).copy()
    if plot_df.empty:
        return

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(plot_df["date"], plot_df["total_pnl"], color="tab:blue", label="Daily PnL")
    ax1.plot(plot_df["date"], plot_df["rolling_7d_avg_pnl"], color="tab:green", linestyle="--", label="7D Rolling Avg PnL")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("PnL", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(plot_df["date"], plot_df["sentiment_numeric"], color="tab:red", alpha=0.5, label="Sentiment")
    ax2.set_ylabel("Sentiment (Fear=0, Greed=1)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(-0.1, 1.1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.title("Sentiment vs Daily PnL Over Time")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_correlation_heatmap(daily: pd.DataFrame, output_path: Path) -> None:
    """Create a heatmap for key numerical features."""
    corr_columns = [
        "sentiment_numeric",
        "total_pnl",
        "average_pnl_per_trade",
        "win_rate",
        "average_leverage",
        "total_trades",
        "execution_price_volatility",
    ]
    available = [col for col in corr_columns if col in daily.columns]
    corr_df = daily[available].dropna(axis=1, how="all")
    if corr_df.shape[1] < 2:
        return

    correlation_matrix = corr_df.corr(numeric_only=True)

    plt.figure(figsize=(9, 7))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_plots(daily: pd.DataFrame) -> None:
    """Generate all requested plots."""
    sns.set_theme(style="whitegrid")
    plot_avg_pnl_by_sentiment(daily, PLOT_FILES["avg_pnl_by_sentiment"])
    plot_pnl_distribution(daily, PLOT_FILES["pnl_distribution_by_sentiment"])
    plot_sentiment_vs_pnl(daily, PLOT_FILES["sentiment_vs_daily_pnl"])
    plot_correlation_heatmap(daily, PLOT_FILES["correlation_heatmap"])


def build_insights(
    sentiment_summary: pd.DataFrame,
    correlations: pd.DataFrame,
    t_tests: pd.DataFrame,
    extreme_summary: pd.DataFrame,
    top_traders: pd.DataFrame,
) -> List[str]:
    """Derive clear textual insights from the analysis outputs."""
    insights: List[str] = []

    if not sentiment_summary.empty and {"fear", "greed"}.issubset(sentiment_summary.index):
        fear_pnl = sentiment_summary.loc["fear", "avg_total_pnl"]
        greed_pnl = sentiment_summary.loc["greed", "avg_total_pnl"]
        better_period = "greed" if greed_pnl > fear_pnl else "fear"
        insights.append(
            f"Trading is more profitable on average during {better_period} periods "
            f"(fear avg daily PnL={fear_pnl:.2f}, greed avg daily PnL={greed_pnl:.2f})."
        )

        fear_trades = sentiment_summary.loc["fear", "avg_trades"]
        greed_trades = sentiment_summary.loc["greed", "avg_trades"]
        active_period = "greed" if greed_trades > fear_trades else "fear"
        insights.append(
            f"Trade frequency is higher during {active_period} periods "
            f"(fear avg trades={fear_trades:.2f}, greed avg trades={greed_trades:.2f})."
        )

        fear_lev = sentiment_summary.loc["fear", "avg_leverage"]
        greed_lev = sentiment_summary.loc["greed", "avg_leverage"]
        if not (pd.isna(fear_lev) and pd.isna(greed_lev)):
            leverage_period = "greed" if greed_lev > fear_lev else "fear"
            insights.append(
                f"Average leverage is higher during {leverage_period} periods "
                f"(fear={fear_lev:.2f}, greed={greed_lev:.2f})."
            )
            if greed_pnl > fear_pnl and greed_lev > fear_lev:
                insights.append(
                    "Higher leverage in greed coincides with stronger profitability, which suggests traders can consider selectively scaling exposure when sentiment improves."
                )
            elif fear_pnl < greed_pnl and fear_lev > greed_lev:
                insights.append(
                    "Leverage appears elevated during weaker fear-period performance, which suggests risk should be tightened when sentiment deteriorates."
                )
        else:
            insights.append("Leverage analysis was limited because the trade dataset does not provide usable leverage values.")

    if not correlations.empty:
        meaningful = correlations.dropna(subset=["correlation"]).copy()
        for _, row in meaningful.iterrows():
            direction = "positive" if row["correlation"] > 0 else "negative"
            insights.append(
                f"Sentiment has a {direction} correlation with {row['metric']} "
                f"(r={row['correlation']:.3f}, p={row['p_value']:.4f})."
            )

    significant = t_tests[(t_tests["p_value"] < 0.05)].copy()
    if not significant.empty:
        for _, row in significant.iterrows():
            higher_group = "greed" if row["greed_mean"] > row["fear_mean"] else "fear"
            insights.append(
                f"The difference in {row['metric']} between fear and greed is statistically significant "
                f"(p={row['p_value']:.4f}), with higher average values during {higher_group}."
            )
    else:
        insights.append("Most fear-vs-greed differences are not statistically significant at the 5% level.")

    if not extreme_summary.empty and len(extreme_summary) >= 2:
        extreme_row = extreme_summary[extreme_summary["period_type"] == "Extreme sentiment"]
        non_extreme_row = extreme_summary[extreme_summary["period_type"] == "Non-extreme sentiment"]
        if not extreme_row.empty and not non_extreme_row.empty:
            extreme_pnl = extreme_row["avg_total_pnl"].iloc[0]
            non_extreme_pnl = non_extreme_row["avg_total_pnl"].iloc[0]
            stronger_period = "extreme sentiment" if extreme_pnl > non_extreme_pnl else "non-extreme sentiment"
            insights.append(
                f"Average profitability is higher during {stronger_period} "
                f"(extreme={extreme_pnl:.2f}, non-extreme={non_extreme_pnl:.2f})."
            )
            if extreme_pnl < non_extreme_pnl:
                insights.append(
                    "Extreme sentiment periods look less favorable on average, so a defensive posture or tighter trade filters may improve outcomes during emotional market regimes."
                )
            else:
                insights.append(
                    "Extreme sentiment periods appear unusually productive, so these regimes may offer tactical opportunities when combined with disciplined execution."
                )

    if not top_traders.empty:
        trader_edges = (
            top_traders.pivot(index="account", columns="sentiment_label", values="average_pnl")
            if {"account", "sentiment_label", "average_pnl"}.issubset(top_traders.columns)
            else pd.DataFrame()
        )
        if not trader_edges.empty and {"fear", "greed"}.intersection(trader_edges.columns):
            trader_edges = trader_edges.fillna(0.0)
            if {"fear", "greed"}.issubset(trader_edges.columns):
                preference = (trader_edges["greed"] - trader_edges["fear"]).sort_values(ascending=False)
                greed_specialists = int((preference > 0).sum())
                fear_specialists = int((preference < 0).sum())
                insights.append(
                    f"Among the top 5 traders, {greed_specialists} perform better in greed while {fear_specialists} perform better in fear, which suggests trader behavior is regime-dependent rather than universally optimal."
                )

    strategy_points = derive_strategy(sentiment_summary, correlations, t_tests, extreme_summary)
    insights.append("Suggested strategy:")
    insights.extend([f"  {point}" for point in strategy_points])
    return insights


def derive_strategy(
    sentiment_summary: pd.DataFrame,
    correlations: pd.DataFrame,
    t_tests: pd.DataFrame,
    extreme_summary: pd.DataFrame,
) -> List[str]:
    """Turn empirical comparisons into practical strategy suggestions."""
    if sentiment_summary.empty or not {"fear", "greed"}.issubset(sentiment_summary.index):
        return ["Collect more labeled overlap data before changing risk based on sentiment."]

    fear_pnl = sentiment_summary.loc["fear", "avg_total_pnl"]
    greed_pnl = sentiment_summary.loc["greed", "avg_total_pnl"]
    fear_win = sentiment_summary.loc["fear", "avg_win_rate"]
    greed_win = sentiment_summary.loc["greed", "avg_win_rate"]
    fear_trades = sentiment_summary.loc["fear", "avg_trades"]
    greed_trades = sentiment_summary.loc["greed", "avg_trades"]
    fear_lev = sentiment_summary.loc["fear", "avg_leverage"]
    greed_lev = sentiment_summary.loc["greed", "avg_leverage"]
    significant_pnl = not t_tests[(t_tests["metric"] == "total_pnl") & (t_tests["p_value"] < 0.05)].empty
    strategies: List[str] = []

    if greed_pnl > fear_pnl and greed_win >= fear_win:
        if significant_pnl:
            strategies.append(
                "Increase exposure selectively during greed periods, because both profitability and win rate are stronger there."
            )
        else:
            strategies.append(
                "Favor greed periods for taking more setups, but keep position-size increases moderate because the profitability gap is not strongly significant."
            )
        strategies.append(
            "During fear periods, tighten entry criteria and prioritize only the highest-conviction trades."
        )

    if fear_pnl > greed_pnl and fear_win >= greed_win:
        strategies.append(
            "Keep risk capital available for fear periods, where the data shows stronger realized performance."
        )
        strategies.append(
            "In greed periods, be more selective and avoid chasing crowded moves."
        )

    if greed_trades > fear_trades and greed_pnl <= fear_pnl:
        strategies.append(
            "Avoid increasing activity just because sentiment is greedy; more trades are not automatically translating into better outcomes."
        )

    if not (pd.isna(fear_lev) and pd.isna(greed_lev)):
        if fear_pnl < greed_pnl and fear_lev >= greed_lev:
            strategies.append(
                "Reduce leverage in fear regimes, since higher or similar leverage there is not being rewarded with better performance."
            )
        elif greed_pnl > fear_pnl and greed_lev > fear_lev:
            strategies.append(
                "Allow leverage expansion only in greed regimes where returns are stronger, and keep strict caps to avoid overextension."
            )

    pnl_corr = correlations.loc[correlations["metric"] == "total_pnl", "correlation"]
    if not pnl_corr.empty and not pd.isna(pnl_corr.iloc[0]):
        if pnl_corr.iloc[0] > 0:
            strategies.append(
                "Use improving sentiment as a supporting signal for risk-on positioning, not as a standalone entry trigger."
            )
        elif pnl_corr.iloc[0] < 0:
            strategies.append(
                "Treat rising fear as a potential contrarian opportunity, but confirm with price action before increasing risk."
            )

    if not extreme_summary.empty and "period_type" in extreme_summary.columns:
        extreme_row = extreme_summary[extreme_summary["period_type"] == "Extreme sentiment"]
        non_extreme_row = extreme_summary[extreme_summary["period_type"] == "Non-extreme sentiment"]
        if not extreme_row.empty and not non_extreme_row.empty:
            if extreme_row["avg_total_pnl"].iloc[0] < non_extreme_row["avg_total_pnl"].iloc[0]:
                strategies.append(
                    "When sentiment becomes extreme, shift toward capital preservation: smaller size, tighter stops, and fewer marginal setups."
                )
            else:
                strategies.append(
                    "When sentiment becomes extreme, focus on momentum continuation setups, because those periods appear to offer above-average opportunity."
                )

    if not strategies:
        strategies.append(
            "Adjust exposure gradually by sentiment, but prioritize trade quality over volume because the edge between fear and greed appears mixed."
        )

    return strategies


def print_section(title: str, df: pd.DataFrame) -> None:
    """Print a small dataframe section cleanly."""
    print(f"\n{title}")
    if df.empty:
        print("No data available.")
    else:
        print(df.to_string(index=False))


def main() -> None:
    """Run the full analysis pipeline."""
    sentiment = load_and_prepare_sentiment(FEAR_GREED_FILE)
    trades = load_and_prepare_trades(HISTORICAL_DATA_FILE)
    merged = merge_trades_with_sentiment(trades, sentiment)
    daily = aggregate_daily_metrics(merged)

    sentiment_summary = summarize_by_sentiment(daily)
    correlations = compute_correlations(daily)
    t_tests = run_t_tests(daily)
    extreme_summary = analyze_extreme_sentiment(daily)
    top_traders = analyze_top_traders(merged)

    merged.to_csv(CLEANED_OUTPUT_FILE, index=False)
    daily.to_csv(DAILY_METRICS_OUTPUT_FILE, index=False)
    save_plots(daily)

    print("\nBitcoin Sentiment and Trader Performance Analysis")
    print("=" * 52)
    print(f"Trades analyzed: {len(merged):,}")
    print(f"Daily observations: {len(daily):,}")
    print(f"Date range: {daily['date'].min().date()} to {daily['date'].max().date()}")

    print_section("Summary Statistics by Sentiment", sentiment_summary.reset_index())
    print_section("Correlation Analysis", correlations)
    print_section("Hypothesis Testing (Welch's t-test)", t_tests)
    print_section("Extreme Sentiment Comparison", extreme_summary)
    print_section("Top 5 Traders vs Sentiment", top_traders)

    insights = build_insights(sentiment_summary, correlations, t_tests, extreme_summary, top_traders)
    print("\nInsights & Strategy")
    print("-" * 20)
    for insight in insights:
        if insight.startswith("  "):
            print(f"  - {insight.strip()}")
        else:
            print(f"- {insight}")

    print("\nSaved outputs:")
    print(f"- {CLEANED_OUTPUT_FILE.name}")
    print(f"- {DAILY_METRICS_OUTPUT_FILE.name}")
    for plot_path in PLOT_FILES.values():
        print(f"- {plot_path.name}")


if __name__ == "__main__":
    main()
