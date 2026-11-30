# Asset–Liability Management and Portfolio Optimization

An independent, fully reproducible Python demonstration using **synthetic inputs**. It brings together a bond asset–liability matching exercise and a constrained multi-asset allocation model. The figures and outputs in this repository come from the public example, not from any private assessment workbook.

## Results at a glance

| Analysis | Illustrative result | Interpretation |
| --- | ---: | --- |
| Liability present value | 9,004.86 | Discounted synthetic payments over 60 years |
| Liability Macaulay duration | 22.83 years | Duration target |
| Longest available bond duration | 19.80 years | A full duration match is infeasible in this asset universe |
| Maximum duration with a 30% cap per bond | 18.34 years | Asset duration remains 4.49 years short |
| Minimum-volatility multi-asset portfolio | 4.90% return / 5.77% volatility | Under the assumed inputs and constraints |
| Maximum-Sharpe multi-asset portfolio | 5.39% return / 6.32% volatility | Sharpe ratio 0.536 at an assumed 2% risk-free rate |

## What the model does

1. Builds a simple annual discount curve by interpolating synthetic spot yields and extrapolating toward a stated long-run rate.
2. Discounts a synthetic 60-year liability schedule and measures its present value and Macaulay duration.
3. Generates coupon dates from each bond's maturity, prices each bond using its own assumed yield, and calculates duration from discounted cash flows.
4. Maximizes bond-portfolio duration with long-only **market-value weights**, full investment, and a 30% single-bond cap. It checks whether asset duration can match the liability.
5. Constructs a positive-semidefinite synthetic covariance matrix, simulates 6,000 feasible portfolios with a fixed random seed, and separately **optimizes** a constrained mean-variance frontier. It identifies minimum-volatility and maximum-Sharpe portfolios.

![Illustrative constrained efficient frontier](figures/efficient_frontier.png)

## Run locally

With Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python src/model.py
```

The script prints the model outputs and regenerates `figures/efficient_frontier.png`. All inputs are declared in `src/model.py`; no Excel file, network connection, or proprietary data is required. The random seed is fixed at 42.

## Assumptions and limitations

- **Data and correlation:** All rates, cash flows, maturities, returns, volatility assumptions and factor exposures are synthetic. They are not forecasts or measured historical estimates.
- **Bond pricing:** Cash-flow times use ACT/365.25 as an annualized approximation. Prices are simplified model dirty prices per 100 of face value; accrued interest, settlement, odd coupons and credit events are omitted.
- **Liability and hedging:** The 30% bond cap and 60-year payment stream are illustrative. A current-value match by scaling holdings does not remove the duration gap, and a duration match alone would not ensure full cash-flow immunization.
- **Portfolio allocation:** The frontier is solved using constrained numerical optimization; the simulated points are a visual comparison, not a uniform sample of the feasible set. Duration of the equity and real-asset categories is set to zero solely for an illustrative weighted duration proxy.
- **Risk measure:** The Sharpe ratio uses a stated 2% risk-free assumption. Transaction costs, taxes, rebalancing and estimation error are outside the model.

This is a demonstration of investment analytics methods, not an investment recommendation.
