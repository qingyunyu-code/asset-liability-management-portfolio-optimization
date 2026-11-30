"""Synthetic asset-liability and multi-asset allocation example.

Run from the project root: python src/model.py
All inputs below are illustrative and were created for this public showcase.
"""

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dateutil.relativedelta import relativedelta
from scipy.optimize import linprog, minimize


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
VALUATION_DATE = datetime(2026, 1, 1)
RNG = np.random.default_rng(42)


def spot_rate(year):
    """Illustrative continuously interpolated annual spot curve."""
    tenors = np.array([1, 2, 5, 10, 20, 30], dtype=float)
    rates = np.array([0.030, 0.033, 0.036, 0.039, 0.042, 0.044])
    if year <= 30:
        return float(np.interp(year, tenors, rates))
    # Explicit long-run assumption; not a regulatory UFR calibration.
    return float(0.040 + (rates[-1] - 0.040) * np.exp(-0.05 * (year - 30)))


def pv_duration(cashflows, times, rates):
    """PV and Macaulay duration under annual effective discount rates."""
    discount = (1 + np.asarray(rates)) ** (-np.asarray(times))
    pv_each = np.asarray(cashflows) * discount
    pv = pv_each.sum()
    if pv <= 0:
        raise ValueError("Positive liability or asset PV required")
    return float(pv), float(np.dot(times, pv_each) / pv)


def bond_cashflows(maturity, annual_coupon, frequency=2):
    """Coupon dates back from maturity, with annualized ACT/365.25 timing.

    Simplification: excludes accrued interest, settlement conventions and
    irregular first coupons; prices are model dirty prices per 100 face.
    """
    if 12 % frequency:
        raise ValueError("Coupon frequency must divide 12")
    dates = []
    date = maturity
    while date > VALUATION_DATE:
        dates.append(date)
        date -= relativedelta(months=12 // frequency)
    dates.reverse()
    times = np.array([(d - VALUATION_DATE).days / 365.25 for d in dates])
    flows = np.full(len(dates), 100 * annual_coupon / frequency)
    flows[-1] += 100
    return flows, times


def analyze_bonds():
    """Maximize asset duration with market-value weights and a 30% cap."""
    names = ["Bond A", "Bond B", "Bond C", "Bond D", "Bond E", "Bond F"]
    maturities = [datetime(y, 1, 1) for y in [2035, 2043, 2050, 2055, 2060, 2065]]
    coupons = [0.042, 0.040, 0.038, 0.035, 0.034, 0.032]
    ytms = [0.041, 0.043, 0.044, 0.045, 0.046, 0.047]
    prices, durations = [], []
    for maturity, coupon, ytm in zip(maturities, coupons, ytms):
        flows, times = bond_cashflows(maturity, coupon)
        price, duration = pv_duration(flows, times, np.full_like(times, ytm))
        prices.append(price)
        durations.append(duration)
    durations = np.array(durations)
    result = linprog(-durations, A_eq=[np.ones(len(names))], b_eq=[1],
                     bounds=[(0, 0.30)] * len(names), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    assert np.isclose(result.x.sum(), 1)
    assert np.all(result.x <= 0.30 + 1e-9)

    years = np.arange(1, 61)
    liability_cf = 300 * (1.015 ** years)  # fully synthetic payment stream
    liability_pv, liability_duration = pv_duration(
        liability_cf, years, np.array([spot_rate(t) for t in years]))
    asset_duration = float(result.x @ durations)
    print("ALM | Liability PV: {:.2f}; liability duration: {:.2f} years".format(
        liability_pv, liability_duration))
    print("ALM | Longest bond: {:.2f}; capped portfolio: {:.2f}; gap: {:.2f} years".format(
        durations.max(), asset_duration, asset_duration - liability_duration))
    for name, price, duration, weight in zip(names, prices, durations, result.x):
        print(f"  {name}: model price {price:.2f}, duration {duration:.2f}, weight {weight:.1%}")
    # Market-value weights make portfolio duration the weighted asset duration.
    # Matching current PV by scaling does not close the duration gap.
    return liability_duration, asset_duration


def bounded_sample(lower, upper, rng):
    """A feasible random portfolio; distribution is illustrative, not uniform."""
    weights = lower.copy()
    remaining = 1 - weights.sum()
    for _ in range(100):
        if remaining < 1e-12:
            break
        capacity = upper - weights
        proposals = rng.dirichlet(np.ones(len(lower))) * remaining
        increment = np.minimum(proposals, capacity)
        weights += increment
        remaining -= increment.sum()
    if remaining >= 1e-10:
        for i in range(len(weights)):
            extra = min(remaining, upper[i] - weights[i])
            weights[i] += extra
            remaining -= extra
    if remaining > 1e-9:
        raise RuntimeError("Failed to fill portfolio")
    return weights


def optimize_allocation():
    """Exact constrained mean-variance frontier plus an illustrative simulation."""
    names = ["Treasury", "IG credit", "High yield", "Global equity", "Real assets"]
    returns = np.array([0.037, 0.049, 0.065, 0.084, 0.070])
    vol = np.array([0.065, 0.082, 0.130, 0.185, 0.155])
    duration = np.array([7.0, 5.5, 3.5, 0.0, 0.0])
    # Synthetic factor exposures guarantee a positive-semidefinite correlation.
    factor = np.array([[0.80, -0.10], [0.65, 0.20], [0.30, 0.55],
                       [-0.15, 0.80], [0.05, 0.65]])
    correlation = factor @ factor.T + np.diag(1 - (factor * factor).sum(axis=1))
    covariance = np.outer(vol, vol) * correlation
    assert np.linalg.eigvalsh(covariance).min() > -1e-12
    lower = np.array([0.10, 0.10, 0.00, 0.00, 0.00])
    upper = np.array([0.45, 0.50, 0.20, 0.45, 0.25])
    bounds = list(zip(lower, upper))
    feasible = {"type": "eq", "fun": lambda w: w.sum() - 1}
    start = np.array([0.30, 0.30, 0.10, 0.20, 0.10])

    def risk(w):
        return float(np.sqrt(w @ covariance @ w))

    def solve(objective, constraints):
        res = minimize(objective, start, method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"ftol": 1e-12, "maxiter": 1000})
        if not res.success or abs(res.x.sum() - 1) > 1e-6:
            raise RuntimeError(f"Optimization failed: {res.message}")
        return res.x

    min_vol = solve(lambda w: w @ covariance @ w, [feasible])
    max_return = solve(lambda w: -w @ returns, [feasible])
    risk_free = 0.02  # explicit synthetic assumption
    max_sharpe = solve(lambda w: -(w @ returns - risk_free) / risk(w), [feasible])
    target_returns = np.linspace(min_vol @ returns, max_return @ returns, 35)
    frontier = []
    for target in target_returns:
        constraints = [feasible, {"type": "eq", "fun": lambda w, t=target: w @ returns - t}]
        w = solve(lambda w: w @ covariance @ w, constraints)
        if abs(w @ returns - target) > 1e-6:
            raise RuntimeError("Frontier target violated")
        frontier.append((risk(w), float(w @ returns)))

    simulations = np.array([bounded_sample(lower, upper, RNG) for _ in range(6000)])
    assert np.allclose(simulations.sum(axis=1), 1, atol=1e-9)
    assert np.all(simulations >= lower - 1e-9) and np.all(simulations <= upper + 1e-9)
    sim_returns = simulations @ returns
    sim_risk = np.sqrt(np.einsum("ij,jk,ik->i", simulations, covariance, simulations))
    print("Multi-asset | Minimum volatility: return {:.2%}, risk {:.2%}".format(
        min_vol @ returns, risk(min_vol)))
    print("Multi-asset | Maximum Sharpe: return {:.2%}, risk {:.2%}, Sharpe {:.3f}".format(
        max_sharpe @ returns, risk(max_sharpe),
        (max_sharpe @ returns - risk_free) / risk(max_sharpe)))
    print("Multi-asset | Max Sharpe duration proxy: {:.2f} years".format(
        max_sharpe @ duration))
    for name, weight in zip(names, max_sharpe):
        print(f"  {name}: {weight:.1%}")

    OUT.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.scatter(sim_risk * 100, sim_returns * 100, s=4, alpha=0.15,
                label="Feasible random portfolios")
    plt.plot(np.array(frontier)[:, 0] * 100, np.array(frontier)[:, 1] * 100,
             color="#ba274a", linewidth=2.5, label="Constrained efficient frontier")
    plt.scatter([risk(min_vol) * 100], [min_vol @ returns * 100],
                color="#17836a", s=90, label="Minimum volatility")
    plt.scatter([risk(max_sharpe) * 100], [max_sharpe @ returns * 100],
                color="#e9a428", s=150, marker="*", label="Maximum Sharpe")
    plt.xlabel("Annualized volatility (%)")
    plt.ylabel("Assumed annual return (%)")
    plt.title("Illustrative constrained asset allocation")
    plt.legend(frameon=False, fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT / "efficient_frontier.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    analyze_bonds()
    optimize_allocation()
