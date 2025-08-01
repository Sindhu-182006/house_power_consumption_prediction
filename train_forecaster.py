from prophet import Prophet
import pandas as pd
import joblib
from pipeline.preprocess import load_and_clean_data

df = load_and_clean_data('data/household_power_consumption.txt')
df_hourly = df.set_index('timestamp').resample('H').mean().reset_index()
df_prophet = df_hourly.rename(columns={'timestamp': 'ds', 'usage_kwh': 'y'})

model = Prophet()
model.fit(df_prophet)

joblib.dump(model, 'models/forecaster.pkl')
print("✅ Model trained and saved to models/forecaster.pkl")