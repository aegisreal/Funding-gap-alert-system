import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

# Simulate 10-year HIV program funding and costs
years = list(range(2015, 2025))
funding = [90 + np.random.normal(0, 8) for _ in years]  # donor grants
costs = [75 + (y - 2015) * 3 + np.random.normal(0, 6) for y in years]  # rising costs

df = pd.DataFrame({'year': years, 'funding': funding, 'costs': costs})
df.set_index('year', inplace=True)

# Fit ARIMA models
try:
    model_funding = ARIMA(df['funding'], order=(1,1,1)).fit()
    model_costs = ARIMA(df['costs'], order=(1,1,1)).fit()
except:
    model_funding = ARIMA(df['funding'], order=(1,0,0)).fit()
    model_costs = ARIMA(df['costs'], order=(1,0,0)).fit()

# Forecast next 5 years
forecast_years = list(range(2025, 2030))
funding_forecast = model_funding.forecast(steps=5)
costs_forecast = model_costs.forecast(steps=5)

# Identify funding gap
gaps = costs_forecast.values - funding_forecast.values
gap_year = None
for i, gap in enumerate(gaps):
    if gap > 0:
        gap_year = forecast_years[i]
        break

# Output
if gap_year:
    print(f"⚠️ Funding shortfall expected in {gap_year}: ${gap:,.0f} million")
else:
    print("No shortfall projected in next 5 years.")

# Visualize
plt.plot(df.index, df['funding'], label='Historical Funding', marker='o')
plt.plot(df.index, df['costs'], label='Historical Costs', marker='s')
plt.plot(forecast_years, funding_forecast, '--', label='Funding Forecast')
plt.plot(forecast_years, costs_forecast, '--', label='Cost Forecast')
plt.axhline(0, color='k', linestyle=':', alpha=0.5)
plt.xlabel("Year"); plt.ylabel("Million USD")
plt.title("HIV Program: Funding vs. Costs Forecast")
plt.legend(); plt.grid(True); plt.show()
