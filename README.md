# Asset–Liability Management and Portfolio Optimization

A Python-based academic project examining bond portfolio immunization and multi-asset allocation under portfolio constraints.

## What I did

- Built a long-term discount curve to value liability cash flows.
- Calculated bond Macaulay and modified durations and tested whether the available bonds could match the liability duration.
- Optimized a long-only bond portfolio subject to a 30% limit per bond.
- Constructed an assumed covariance matrix and simulated feasible multi-asset portfolios to examine return, volatility and duration.

## Key finding

Full duration matching was infeasible with the bonds available in the case: the gross liability duration was approximately 29.31 years, while the longest-duration bond was approximately 18.39 years. The constrained bond portfolio reached approximately 16.97 years.

## Model limitations

The long-term yield curve and cross-asset correlations rely on stated assumptions. The multi-asset frontier is an approximation based on simulated portfolios, rather than an exact optimized frontier. This is an academic modelling exercise, not an investment recommendation.

## Tools

Python, NumPy, pandas, SciPy, Matplotlib and Excel.
