"""
Commodity price risk model for a hypothetical metals buyer.

Idea: a company has to buy copper and aluminium (priced in USD) and pays in INR.
Daily loss = the rise in the INR cost of those metals from one day to the next.
So both a metal price rise and a weaker rupee hurt the company.

What this script does:
  1. downloads prices (copper, aluminium, USD/INR) from Yahoo Finance
  2. converts metal returns to INR returns
  3. VaR three ways: historical, parametric (normal), Monte Carlo
  4. Expected Shortfall (average loss on the bad days beyond VaR)
  5. rolling backtest of the VaR
  6. simple stress tests
Results go to results/, charts go to images/.
"""
import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

START = "2015-01-01"
EXPOSURE = {"copper": 250_000_000, "aluminium": 150_000_000}  # INR, hypothetical numbers
CONFIDENCE = [0.95, 0.99]
WINDOW = 250      # trading days used for the rolling backtest
N_SIMS = 100_000  # Monte Carlo simulations

np.random.seed(42)
os.makedirs("images", exist_ok=True)
os.makedirs("results", exist_ok=True)


def get_close(ticker):
    df = yf.download(ticker, start=START, progress=False, auto_adjust=True)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):   # newer yfinance versions return a DataFrame
        close = close.iloc[:, 0]
    return close.dropna()


def load_data():
    copper = get_close("HG=F")        # COMEX copper, USD per pound
    alu = get_close("ALI=F")          # COMEX aluminium, USD per tonne
    fx = get_close("USDINR=X")
    alu_in_usd = True
    if len(alu) < 1000:
        print("ALI=F has too little data, using Hindalco (HINDALCO.NS) as an aluminium proxy")
        alu = get_close("HINDALCO.NS")  # already in INR
        alu_in_usd = False
    prices = pd.concat([copper, alu, fx], axis=1,
                       keys=["copper", "aluminium", "usdinr"]).dropna()
    prices.to_csv("results/prices.csv")
    return prices, alu_in_usd


def inr_returns(prices, alu_in_usd):
    # log returns: INR return of a USD-priced metal = metal return + USDINR return
    r = np.log(prices / prices.shift(1)).dropna()
    out = pd.DataFrame(index=r.index)
    out["copper"] = r["copper"] + r["usdinr"]
    out["aluminium"] = r["aluminium"] + (r["usdinr"] if alu_in_usd else 0)
    return out


def historical_var(loss, c):
    return np.percentile(loss, c * 100)


def parametric_var(loss, c):
    return loss.mean() + loss.std() * norm.ppf(c)


def monte_carlo_var(ret, exposure, c):
    sims = np.random.multivariate_normal(ret.mean().values, ret.cov().values, N_SIMS)
    sim_loss = sims @ exposure
    return np.percentile(sim_loss, c * 100)


def expected_shortfall(loss, c):
    var = historical_var(loss, c)
    return loss[loss >= var].mean()


def backtest(loss, c):
    # VaR for each day uses only the previous WINDOW days
    var_roll = loss.rolling(WINDOW).quantile(c).shift(1)
    valid = var_roll.notna()
    breaches = loss[valid] > var_roll[valid]
    return var_roll, breaches


def stress_tests(alu_in_usd, loss):
    cu, al = EXPOSURE["copper"], EXPOSURE["aluminium"]
    fx_exposed = cu + (al if alu_in_usd else 0)
    rows = [
        ("Copper price +20%", cu * 0.20),
        ("Rupee weakens 8% (USDINR +8%)", fx_exposed * 0.08),
        ("Copper +20% and rupee -8%", cu * 0.20 + fx_exposed * 0.08),
    ]
    for date, value in loss.nlargest(5).items():
        rows.append((f"Historical worst day: {date.date()}", value))
    return pd.DataFrame(rows, columns=["scenario", "loss_inr"])


def main():
    prices, alu_in_usd = load_data()
    ret = inr_returns(prices, alu_in_usd)
    exposure = np.array([EXPOSURE["copper"], EXPOSURE["aluminium"]], dtype=float)
    loss = pd.Series(ret.values @ exposure, index=ret.index)

    print(f"Data: {prices.index[0].date()} to {prices.index[-1].date()}, {len(ret)} daily returns")

    # VaR and ES table
    rows = []
    for c in CONFIDENCE:
        rows.append({
            "confidence": c,
            "historical_var": historical_var(loss, c),
            "parametric_var": parametric_var(loss, c),
            "monte_carlo_var": monte_carlo_var(ret, exposure, c),
            "expected_shortfall": expected_shortfall(loss, c),
        })
    summary = pd.DataFrame(rows).set_index("confidence")
    summary.to_csv("results/var_summary.csv")
    print("\n1-day VaR and Expected Shortfall (INR):")
    print((summary / 1e5).round(2).to_string(), "\n(values in lakh INR)")

    # backtest
    print("\nBacktest (rolling %d-day historical VaR):" % WINDOW)
    bt_rows = []
    for c in CONFIDENCE:
        var_roll, breaches = backtest(loss, c)
        rate = breaches.mean()
        print(f"  {int(c*100)}%: {breaches.sum()} breaches out of {len(breaches)} days "
              f"= {rate*100:.2f}% (expected {(1-c)*100:.0f}%)")
        bt_rows.append({"confidence": c, "breaches": int(breaches.sum()),
                        "days": len(breaches), "breach_rate": rate})
    pd.DataFrame(bt_rows).to_csv("results/backtest_summary.csv", index=False)

    # stress tests
    stress = stress_tests(alu_in_usd, loss)
    stress.to_csv("results/stress_tests.csv", index=False)
    print("\nStress tests (loss in lakh INR):")
    print((stress.assign(loss_inr=stress.loss_inr / 1e5).round(2)).to_string(index=False))

    # charts
    (prices / prices.iloc[0] * 100).plot(figsize=(10, 5), title="Prices rebased to 100")
    plt.ylabel("Index"); plt.tight_layout(); plt.savefig("images/prices.png", dpi=120); plt.close()

    plt.figure(figsize=(10, 5))
    plt.hist(loss / 1e5, bins=80, color="steelblue")
    plt.axvline(summary.loc[0.99, "historical_var"] / 1e5, color="red", label="99% VaR")
    plt.axvline(summary.loc[0.95, "historical_var"] / 1e5, color="orange", label="95% VaR")
    plt.title("Daily loss distribution (lakh INR)"); plt.legend()
    plt.tight_layout(); plt.savefig("images/loss_distribution.png", dpi=120); plt.close()

    var_roll, breaches = backtest(loss, 0.95)
    plt.figure(figsize=(11, 5))
    plt.plot(loss.index, loss / 1e5, lw=0.5, label="Daily loss", color="grey")
    plt.plot(var_roll.index, var_roll / 1e5, color="orange", label="Rolling 95% VaR")
    hit = breaches[breaches].index
    plt.scatter(hit, loss[hit] / 1e5, color="red", s=8, label="Breach")
    plt.title("Backtest of 95% VaR (lakh INR)"); plt.legend()
    plt.tight_layout(); plt.savefig("images/backtest_95.png", dpi=120); plt.close()

    print("\nDone. See results/ and images/")


if __name__ == "__main__":
    main()
