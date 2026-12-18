

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats

warnings.filterwarnings("ignore")

TICKER_Y = "KO"
TICKER_X = "PEP"
UNIVERSE = ["KO", "PEP", "KDP", "PG", "CL", "KMB", "GIS", "MDLZ"]
START = "2018-01-01"
END = None
TRAIN_FRAC = 0.6
ZSCORE_WINDOW = 30
ENTRY_Z = 2.0
EXIT_Z = 0.5
COST = 0.0005
TRADING_DAYS = 252
ROLL_CORR_WIN = 60
ROLL_BETA_WIN = 252
ROLL_COINT_WIN = 252
ROLL_COINT_STEP = 21
ROLL_SHARPE_WIN = 126
OUT_DIR = "analysis_plots"

os.makedirs(OUT_DIR, exist_ok=True)



def download_universe(tickers, retries=3):
    """Download adjusted close prices for all tickers. Retries on empty results."""
    for attempt in range(1, retries + 1):
        raw = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)
        if not raw.empty:
            close = raw["Close"].dropna(axis=1, how="all").dropna()
            if len(close) > 100:
                return close
        print(f"Attempt {attempt}: no usable data, retrying...")
        time.sleep(3)
    raise RuntimeError("Download failed. See the troubleshooting steps from earlier.")



def fit_ols(y, x):
    """Return (alpha, beta) from y = alpha + beta * x."""
    model = sm.OLS(y, sm.add_constant(x)).fit()
    return float(model.params.iloc[0]), float(model.params.iloc[1])


def zscore(series, window):
    return (series - series.rolling(window).mean()) / series.rolling(window).std()


def half_life(spread):
    """
    Estimate the mean-reversion half-life from the AR(1) regression
    delta_spread_t = lambda * spread_{t-1} + c.
    Half-life = -ln(2) / lambda. Lower is faster reversion.
    """
    d = pd.concat([spread.shift(1), spread.diff()], axis=1).dropna()
    model = sm.OLS(d.iloc[:, 1], sm.add_constant(d.iloc[:, 0])).fit()
    lam = model.params.iloc[1]
    return -np.log(2) / lam if lam < 0 else np.inf


def positions_from_z(z, allow=None, entry=ENTRY_Z, exit_=EXIT_Z):
    """+1 = long spread, -1 = short spread, 0 = flat."""
    pos, current = [], 0
    for t, val in z.items():
        ok = True if allow is None else bool(allow.get(t, False))
        if np.isnan(val):
            current = 0
        elif current == 0:
            if val > entry and ok:
                current = -1
            elif val < -entry and ok:
                current = 1
        elif current == 1 and val >= -exit_:
            current = 0
        elif current == -1 and val <= exit_:
            current = 0
        pos.append(current)
    return pd.Series(pos, index=z.index)


def strategy_returns(pos, spread_ret):
    """Yesterday's position earns today's return. Costs apply on position changes."""
    held = pos.shift(1).fillna(0)
    cost = pos.diff().abs().fillna(0) * COST
    return held * spread_ret - cost


def extract_trades(pos, ret):
    """
    Turn the daily position series into one row per trade.
    A trade is a run of consecutive days where the held position is nonzero.
    """
    held = pos.shift(1).fillna(0)
    active = (held != 0).values
    dates = held.index
    rows = []
    start = None

    def make_row(s, e):
        seg = dates[s:e]
        return {
            "entry": seg[0],
            "exit": seg[-1],
            "days": len(seg),
            "direction": "long spread" if held.loc[seg[0]] > 0 else "short spread",
            "pnl": ret.loc[seg].sum(),
        }

    for i, is_active in enumerate(active):
        if is_active and start is None:
            start = i
        elif not is_active and start is not None:
            rows.append(make_row(start, i))
            start = None
    if start is not None:
        rows.append(make_row(start, len(active)))
    return pd.DataFrame(rows)


def heatmap(ax, mat, row_labels, col_labels, title, fmt="{:.2f}", cmap="RdYlGn"):
    im = ax.imshow(mat, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)


def save(fig, name):
    path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  saved {path}")


# ============================== 1. PRICE BEHAVIOR ==============================
def plot_price_behavior(prices, split_date):
    print("\n[1] Price behavior")
    norm = prices / prices.iloc[0] * 100

    fig, ax = plt.subplots(figsize=(11, 4.5))
    norm.plot(ax=ax)
    ax.axvline(split_date, color="k", ls="--", label="train/test split")
    ax.set_title(f"Rebased prices (start = 100): {TICKER_Y} vs {TICKER_X}")
    ax.set_ylabel("Rebased price")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "01_rebased_prices")
    plt.show()

    rets = prices.pct_change().dropna()
    roll_corr = rets[TICKER_Y].rolling(ROLL_CORR_WIN).corr(rets[TICKER_X])
    full_corr = rets[TICKER_Y].corr(rets[TICKER_X])

    fig, ax = plt.subplots(figsize=(11, 4))
    roll_corr.plot(ax=ax, label=f"{ROLL_CORR_WIN}-day rolling correlation")
    ax.axhline(full_corr, color="r", ls="--", label=f"full-period correlation = {full_corr:.2f}")
    ax.axvline(split_date, color="k", ls="--")
    ax.set_title("Daily return correlation over time")
    ax.set_ylim(-1, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "02_rolling_correlation")
    plt.show()


# ============================== 2. HEDGE RATIO ==============================
def plot_hedge_ratio(log_p, split, alpha, beta):
    print("\n[2] Hedge ratio stability")
    ly, lx = log_p[TICKER_Y], log_p[TICKER_X]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(lx.iloc[:split], ly.iloc[:split], s=6, alpha=0.5, label="train")
    ax.scatter(lx.iloc[split:], ly.iloc[split:], s=6, alpha=0.5, color="orange", label="test")
    xs = np.linspace(lx.min(), lx.max(), 100)
    ax.plot(xs, alpha + beta * xs, color="red", lw=2, label=f"fit: beta = {beta:.3f}")
    ax.set_xlabel(f"log {TICKER_X}")
    ax.set_ylabel(f"log {TICKER_Y}")
    ax.set_title("Regression of log prices (fit on training data)")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "03_regression_scatter")
    plt.show()

    roll_beta = ly.rolling(ROLL_BETA_WIN).cov(lx) / lx.rolling(ROLL_BETA_WIN).var()
    fig, ax = plt.subplots(figsize=(11, 4))
    roll_beta.plot(ax=ax, label=f"rolling beta ({ROLL_BETA_WIN}-day window)")
    ax.axhline(beta, color="r", ls="--", label="training beta")
    ax.axvline(log_p.index[split], color="k", ls="--")
    ax.set_title("Does the hedge ratio drift over time?")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "04_rolling_beta")
    plt.show()

    # Rolling cointegration p-values
    dates, pvals = [], []
    for i in range(ROLL_COINT_WIN, len(ly), ROLL_COINT_STEP):
        _, p, _ = coint(ly.iloc[i - ROLL_COINT_WIN:i], lx.iloc[i - ROLL_COINT_WIN:i])
        dates.append(ly.index[i - 1])
        pvals.append(p)
    pser = pd.Series(pvals, index=dates)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(pser.index, pser.values, marker="o", ms=3, lw=1, label="coint p-value")
    ax.axhline(0.05, color="r", ls="--", label="0.05 threshold")
    ax.axvline(log_p.index[split], color="k", ls="--")
    ax.set_title(f"Rolling cointegration test ({ROLL_COINT_WIN}-day windows)")
    ax.set_ylabel("p-value (lower = stronger evidence)")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "05_rolling_cointegration")
    plt.show()


# ============================== 3. SPREAD STATISTICS ==============================
def plot_spread_statistics(spread, z, split_date):
    print("\n[3] Spread statistics")
    mu = spread.rolling(ZSCORE_WINDOW).mean()
    sd = spread.rolling(ZSCORE_WINDOW).std()

    fig, ax = plt.subplots(figsize=(11, 5))
    spread.plot(ax=ax, color="black", lw=1, label="spread")
    mu.plot(ax=ax, color="blue", lw=1, label=f"{ZSCORE_WINDOW}-day mean")
    for k, c in [(1, "green"), (2, "red")]:
        ax.plot(mu + k * sd, color=c, ls="--", lw=0.8, label=f"+/-{k} sigma")
        ax.plot(mu - k * sd, color=c, ls="--", lw=0.8)
    ax.axvline(split_date, color="k", ls=":", label="train/test split")
    ax.set_title("Spread with rolling bands")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, "06_spread_bands")
    plt.show()

    z_clean = z.dropna()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].hist(z_clean, bins=60, density=True, alpha=0.6, color="steelblue")
    xs = np.linspace(z_clean.min(), z_clean.max(), 200)
    axes[0].plot(xs, stats.norm.pdf(xs), color="red", label="standard normal")
    axes[0].axvline(ENTRY_Z, color="k", ls="--")
    axes[0].axvline(-ENTRY_Z, color="k", ls="--")
    axes[0].set_title("Z-score distribution")
    axes[0].legend()

    plot_acf(spread.dropna(), lags=60, ax=axes[1], alpha=0.05)
    axes[1].set_title("Autocorrelation of spread (60 lags)")

    stats.probplot(z_clean, dist="norm", plot=axes[2])
    axes[2].set_title("Q-Q plot of z-score vs normal")

    plt.tight_layout()
    save(fig, "07_spread_distribution_acf_qq")
    plt.show()


def print_spread_tests(spread, pval):
    hl = half_life(spread)
    adf_p = adfuller(spread.dropna())[1]
    print(f"  Engle-Granger p-value (training): {pval:.4f}")
    print(f"  ADF p-value on full spread:       {adf_p:.4f}  (below 0.05 suggests stationarity)")
    print(f"  Estimated half-life:              {hl:.1f} trading days")
    if hl < 60:
        print(f"  -> Half-life is short. A {ZSCORE_WINDOW}-day z-score window is reasonable.")
    else:
        print("  -> Half-life is long. Consider a longer window or a different pair.")


# ============================== 4. BACKTEST DASHBOARD ==============================
def plot_backtest_dashboard(ret_test, test_start):
    print("\n[4] Backtest dashboard (test period)")
    eq = (1 + ret_test).cumprod()
    dd = eq / eq.cummax() - 1
    roll_sharpe = (ret_test.rolling(ROLL_SHARPE_WIN).mean()
                   / ret_test.rolling(ROLL_SHARPE_WIN).std() * np.sqrt(TRADING_DAYS))

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(eq.index, eq.values, color="tab:blue")
    axes[0].axhline(1, color="gray", ls=":")
    axes[0].set_title("Equity curve (growth of $1)")
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(dd.index, dd.values, 0, color="tab:red", alpha=0.5)
    axes[1].set_title(f"Drawdown (worst = {dd.min():.1%})")
    axes[1].grid(alpha=0.3)

    axes[2].plot(roll_sharpe.index, roll_sharpe.values, color="tab:purple")
    axes[2].axhline(0, color="gray", ls=":")
    axes[2].set_title(f"Rolling {ROLL_SHARPE_WIN}-day Sharpe ratio")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    save(fig, "08_backtest_dashboard")
    plt.show()


# ============================== 5. RETURN ANALYSIS ==============================
def plot_return_analysis(ret_test):
    print("\n[5] Return distribution and monthly returns")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(ret_test, bins=60, color="steelblue", alpha=0.7, density=True)
    ax.axvline(0, color="k", ls="--")
    ax.axvline(ret_test.mean(), color="red", label=f"mean = {ret_test.mean():.4%}")
    skew, kurt = ret_test.skew(), ret_test.kurt()
    ax.set_title(f"Daily strategy returns (skew {skew:.2f}, excess kurtosis {kurt:.2f})")
    ax.legend()
    save(fig, "09_return_histogram")
    plt.show()

    monthly = (1 + ret_test).resample("ME").prod() - 1
    df = monthly.to_frame("r")
    df["year"] = df.index.year
    df["month"] = df.index.month
    pivot = df.pivot(index="year", columns="month", values="r")
    col_labels = [pd.Timestamp(2000, m, 1).strftime("%b") for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(11, max(3, 0.5 * len(pivot) + 1)))
    heatmap(ax, pivot.values, [str(y) for y in pivot.index], col_labels,
            "Monthly strategy returns (test period)", fmt="{:.1%}")
    save(fig, "10_monthly_returns_heatmap")
    plt.show()


# ============================== 6. TRADE ANALYSIS ==============================
def plot_trade_analysis(trades):
    print("\n[6] Trade-level analysis")
    if trades.empty:
        print("  No trades in the test period.")
        return

    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]
    win_rate = len(wins) / len(trades)
    profit_factor = (wins["pnl"].sum() / abs(losses["pnl"].sum())
                     if len(losses) and losses["pnl"].sum() != 0 else np.inf)
    print(f"  Trades: {len(trades)} | win rate: {win_rate:.1%} | "
          f"avg P&L per trade: {trades['pnl'].mean():.2%} | "
          f"avg holding: {trades['days'].mean():.1f} days | "
          f"profit factor: {profit_factor:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    colors = ["tab:green" if p > 0 else "tab:red" for p in trades["pnl"]]
    axes[0].bar(range(len(trades)), trades["pnl"].values, color=colors)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_title("P&L per trade (green = win)")
    axes[0].set_xlabel("Trade number")

    axes[1].hist(trades["days"], bins=min(20, trades["days"].nunique()),
                 color="steelblue", alpha=0.8)
    axes[1].axvline(trades["days"].mean(), color="red", ls="--",
                    label=f"mean = {trades['days'].mean():.1f} days")
    axes[1].set_title("Holding period distribution")
    axes[1].set_xlabel("Days held")
    axes[1].legend()

    for direction, marker in [("long spread", "^"), ("short spread", "v")]:
        sub = trades[trades["direction"] == direction]
        axes[2].scatter(sub["days"], sub["pnl"], marker=marker, s=50, alpha=0.7, label=direction)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_title("Holding days vs P&L")
    axes[2].set_xlabel("Days held")
    axes[2].set_ylabel("Trade P&L")
    axes[2].legend()

    plt.tight_layout()
    save(fig, "11_trade_analysis")
    plt.show()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.step(range(len(trades)), trades["pnl"].cumsum().values, where="post", color="tab:blue")
    ax.set_title("Cumulative P&L across trades (sum of trade returns)")
    ax.set_xlabel("Trade number")
    ax.grid(alpha=0.3)
    save(fig, "12_cumulative_trade_pnl")
    plt.show()


# ============================== 7. PARAMETER SENSITIVITY ==============================
def plot_sensitivity(z, spread_ret, train_idx):
    """Sharpe ratio across entry and exit thresholds. Training period only, to avoid peeking."""
    print("\n[7] Parameter sensitivity (training period only)")
    entries = np.arange(1.0, 3.01, 0.5)
    exits = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    grid = np.full((len(exits), len(entries)), np.nan)

    for i, ex in enumerate(exits):
        for j, en in enumerate(entries):
            if ex >= en:
                continue
            pos = positions_from_z(z.loc[train_idx], entry=en, exit_=ex)
            r = strategy_returns(pos, spread_ret.loc[train_idx]).dropna()
            if r.std() > 0:
                grid[i, j] = r.mean() / r.std() * np.sqrt(TRADING_DAYS)

    fig, ax = plt.subplots(figsize=(8, 5))
    heatmap(ax, grid, [f"exit {e}" for e in exits], [f"entry {en}" for en in entries],
            "Sharpe ratio by threshold (training data)")
    ax.set_xlabel("Entry threshold")
    ax.set_ylabel("Exit threshold")
    save(fig, "13_sensitivity_heatmap")
    plt.show()
    print("  Note: choose thresholds from this training-period grid only, then report the test result once.")


# ============================== 8. PAIR SCAN ==============================
def plot_universe_scan(universe_prices, split):
    print("\n[8] Multi-stock pair scan")
    tickers = list(universe_prices.columns)
    rets = universe_prices.pct_change().dropna()
    corr = rets.corr().values

    log_train = np.log(universe_prices.iloc[:split])
    n = len(tickers)
    pmat = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            _, p, _ = coint(log_train.iloc[:, i], log_train.iloc[:, j])
            pmat[i, j] = pmat[j, i] = p

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    heatmap(axes[0], corr, tickers, tickers, "Daily return correlation", fmt="{:.2f}", cmap="RdBu_r")
    heatmap(axes[1], pmat, tickers, tickers,
            "Cointegration p-value (training) - low = candidate pair",
            fmt="{:.3f}", cmap="RdYlGn_r")
    plt.tight_layout()
    save(fig, "14_pair_scan_heatmaps")
    plt.show()

    ranked = []
    for i in range(n):
        for j in range(i + 1, n):
            ranked.append((tickers[i], tickers[j], corr[i, j], pmat[i, j]))
    ranked = sorted(ranked, key=lambda r: r[3])
    print("  Top 5 pairs by cointegration p-value:")
    for a, b, c, p in ranked[:5]:
        print(f"    {a:>5} / {b:<5}  corr = {c:.2f}   p = {p:.4f}")


# ============================== MAIN ==============================
def main():
    universe = download_universe(UNIVERSE)
    print(f"Loaded {len(universe)} days for {list(universe.columns)}")
    prices = universe[[TICKER_Y, TICKER_X]]
    log_p = np.log(prices)

    split = int(len(log_p) * TRAIN_FRAC)
    split_date = log_p.index[split]
    test_start = log_p.index[split]
    train_idx = log_p.index[:split]

    # Model estimates come from the training period only
    alpha, beta = fit_ols(log_p[TICKER_Y].iloc[:split], log_p[TICKER_X].iloc[:split])
    _, pval, _ = coint(log_p[TICKER_Y].iloc[:split], log_p[TICKER_X].iloc[:split])

    spread = log_p[TICKER_Y] - beta * log_p[TICKER_X]
    z = zscore(spread, ZSCORE_WINDOW)
    rets = prices.pct_change()
    spread_ret = (rets[TICKER_Y] - beta * rets[TICKER_X]) / (1 + abs(beta))

    pos_full = positions_from_z(z)
    ret_full = strategy_returns(pos_full, spread_ret)
    ret_test = ret_full.loc[log_p.index[split:]]
    pos_test = pos_full.loc[log_p.index[split:]]

    print(f"Hedge ratio beta = {beta:.4f} (alpha = {alpha:.4f})")
    print(f"Training: {train_idx[0].date()} to {train_idx[-1].date()}")
    print(f"Test:     {test_start.date()} to {log_p.index[-1].date()}")

    # Analysis sections
    plot_price_behavior(prices, split_date)
    plot_hedge_ratio(log_p, split, alpha, beta)
    print("\n[3] Spread statistics")
    print_spread_tests(spread.loc[train_idx], pval)
    plot_spread_statistics(spread, z, split_date)
    plot_backtest_dashboard(ret_test, test_start)
    plot_return_analysis(ret_test)

    trades = extract_trades(pos_full, ret_full)
    trades_test = trades[trades["entry"] >= test_start].reset_index(drop=True)
    plot_trade_analysis(trades_test)

    plot_sensitivity(z, spread_ret, train_idx)
    plot_universe_scan(universe, split)

    # Final summary
    eq = (1 + ret_test).cumprod()
    print("\n=== Test-period summary ===")
    print(f"  Cumulative return: {eq.iloc[-1] - 1:.2%}")
    print(f"  Sharpe ratio:      {ret_test.mean() / ret_test.std() * np.sqrt(TRADING_DAYS):.2f}")
    print(f"  Max drawdown:      {(eq / eq.cummax() - 1).min():.2%}")
    print(f"  Trades:            {len(trades_test)}")
    print(f"\nAll charts saved in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()