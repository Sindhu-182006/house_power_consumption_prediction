import pandas as pd

def load_and_clean_data(file_path):
    df = pd.read_csv(file_path, sep=';', na_values='?', low_memory=False)

    # Combine date and time
    df['timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    df = df.drop(columns=['Date', 'Time'])

    # Use only global active power for this project
    df = df[['timestamp', 'Global_active_power']].rename(columns={'Global_active_power': 'usage_kwh'})
    df = df.dropna()
    df = df[df['usage_kwh'] > 0]

    # Optional: save cleaned version
    df.to_csv('data/energy_data.csv', index=False)

    return df