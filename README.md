# Commodity Price Risk Model (VaR and Expected Shortfall)

I am a Metallurgical and Materials Engineering student, so I wanted a risk project built around metals instead of the usual stock portfolio. This models the daily loss a company could face when it has to buy copper and aluminium, which are priced in USD, and pays in INR.

## Problem
A metals buyer is hurt in two ways: when metal prices rise, and when the rupee weakens against the dollar. How much could it lose in one day, and how bad is it in a stress scenario?

The exposure is hypothetical: Rs 25 crore of copper and Rs 15 crore of aluminium. I chose these numbers myself.

## Data
- Copper: COMEX futures (HG=F), Yahoo Finance
- Aluminium: COMEX futures (ALI=F), Yahoo Finance (if the data was too short the script uses Hindalco as a proxy, and prints a message when it does)
- USD/INR exchange rate (USDINR=X)
- Period: 2015 to date, daily

## Method
1. Daily log returns for each price. For a USD-priced metal, the INR return is the metal return plus the USD/INR return.
2. Daily loss = exposure x INR return, summed over both metals.
3. 1-day VaR at 95% and 99% by three methods:
   - Historical: percentile of past losses
   - Parametric: assumes losses are normally distributed
   - Monte Carlo: 100,000 simulated days using the covariance of returns
4. Expected Shortfall: average loss on the days worse than the VaR.
5. Backtest: VaR recalculated every day from the previous 250 days, then I count how often the real loss was bigger.
6. Stress tests: copper +20%, rupee -8%, both together, and the worst days in the data.

## Results
1-day VaR and Expected Shortfall, in lakh INR, for a Rs 40 crore exposure:

| Confidence | Historical VaR | Parametric VaR | Monte Carlo VaR | Expected Shortfall |
|---|---|---|---|---|
| 95% | 83.24 | 87.34 | 87.17 | 111.55 |
| 99% | 128.84 | 123.02 | 124.08 | 158.44 |

Backtest (rolling 250-day VaR): 154 breaches in 2707 days at 95% (5.69%, expected 5%), and 44 breaches at 99% (1.63%, expected 1%).

![Loss distribution](images/loss_distribution.png)
![Backtest](images/backtest_95.png)

Stress test: a 20% rise in copper plus an 8% weaker rupee would cost about 820 lakh INR (Rs 8.2 crore). The worst single day in the data was 8 July 2025, with a loss of about 331 lakh INR.

What I noticed: At 99% confidence the historical VaR (128.84 lakh) was higher than the parametric VaR (123.02 lakh). This suggests that metal prices and the rupee have fatter tails than a normal distribution, so the normal assumption underestimates extreme days. Expected Shortfall at 99% was 158.44 lakh, which is the average loss on days worse than VaR, so the bad days are noticeably worse than the VaR line itself. In the backtest the breach rate was a bit above what was expected (5.69% vs 5% at 95%, and 1.63% vs 1% at 99%). This means the model slightly underestimates risk, probably because a 250-day window reacts slowly when volatility suddenly rises.

## Limitations
- The exposure is made up, not a real company's.
- Parametric and Monte Carlo VaR assume returns are normal, but metal returns have fat tails, so they can understate extreme days.
- Futures prices are used as a proxy for physical metal prices.
- The stress scenarios simply add the effects together and ignore correlation between copper and the rupee.
- Only 1-day VaR. No hedging is modelled.

## What I would do next
- Add a 10-day VaR
- Try a GARCH model for changing volatility
- Model a hedge (for example a forward contract on USD/INR) and see how much it reduces VaR

## How to run
```
pip install -r requirements.txt
python commodity_var.py
```
The script generates result tables and chart files. The output
locations depend on the paths configured in `commodity_var.py`.
