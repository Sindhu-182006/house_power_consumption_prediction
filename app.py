# app.py
import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from pipeline.preprocess import load_and_clean_data
from utils.visualizer import usage_line_chart
from models.recommender import generate_recommendation

# ----------------------------
# 🌐 PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="AI Energy Platform", layout="wide")

# ----------------------------
# 📊 Load and prepare data
# ----------------------------
df = load_and_clean_data('data/household_power_consumption.txt')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df_hourly = df.set_index('timestamp').resample('H').mean().reset_index()

# ----------------------------
# 🎛 SIDEBAR
# ----------------------------
st.sidebar.title("⚡ AI Energy Dashboard")
view = st.sidebar.radio("Choose View", ["Dashboard", "Forecast", "Recommendations"])

# Optional: Date Filter
st.sidebar.subheader("📅 Filter Date Range")
start_date = st.sidebar.date_input("Start Date", df_hourly['timestamp'].min().date())
end_date = st.sidebar.date_input("End Date", df_hourly['timestamp'].max().date())

filtered_df = df_hourly[
    (df_hourly['timestamp'].dt.date >= start_date) &
    (df_hourly['timestamp'].dt.date <= end_date)
]

# ----------------------------
# 📊 DASHBOARD
# ----------------------------
if view == "Dashboard":
    st.title("📊 Real-Time Energy Dashboard")
    st.markdown(f"Showing data from *{start_date}* to *{end_date}*")
    st.plotly_chart(usage_line_chart(filtered_df))

    st.subheader("📌 Usage Stats")
    st.metric("🔋 Average Usage", f"{filtered_df['usage_kwh'].mean():.2f} kWh")
    st.metric("🚀 Peak Usage", f"{filtered_df['usage_kwh'].max():.2f} kWh")
    st.metric("🌙 Min Usage", f"{filtered_df['usage_kwh'].min():.2f} kWh")

    # Peak Hour
    peak_row = filtered_df.loc[filtered_df['usage_kwh'].idxmax()]
    st.markdown(f"📍 Peak Hour: *{peak_row['timestamp']}* with *{peak_row['usage_kwh']:.2f} kWh*")

    st.download_button("📥 Download CSV", data=filtered_df.to_csv(index=False), file_name="filtered_usage.csv")

    # -----------------------------------------
    # 🤖 Chatbot in Dashboard ("Issue Here")
    # -----------------------------------------
    st.divider()
    st.subheader("🤖 Issue Here - AI Energy Assistant")
    st.markdown("Having a problem? Ask me anything energy-related!")

    if "chat_history_dash" not in st.session_state:
        st.session_state.chat_history_dash = []

    user_input = st.chat_input("Describe your energy issue...")

    if user_input:
        from models.chatbot import handle_user_query
        with st.spinner("Analyzing your issue..."):
            try:
                response = handle_user_query(user_input)
                st.session_state.chat_history_dash.append(("user", user_input))
                st.session_state.chat_history_dash.append(("ai", response))
            except Exception as e:
                st.error(f"❌ Chatbot error: {str(e)}")

    for role, message in st.session_state.chat_history_dash:
        st.chat_message("user" if role == "user" else "assistant").write(message)

# ----------------------------
# 🔮 FORECAST
# ----------------------------
elif view == "Forecast":
    st.title("📈 Energy Forecast (Next 24 Hours)")
    model = joblib.load('models/forecaster.pkl')
    future = model.make_future_dataframe(periods=24, freq='H')
    forecast = model.predict(future)
    forecast_data = forecast[['ds', 'yhat']].rename(columns={'ds': 'timestamp', 'yhat': 'predicted_kwh'})

    st.line_chart(forecast_data.set_index('timestamp'))
    st.download_button("📥 Download Forecast", forecast_data.to_csv(index=False), "forecast.csv")

    st.subheader("📊 Forecast Summary")
    st.write(f"Average Predicted: *{forecast_data['predicted_kwh'].mean():.2f} kWh*")
    st.write(f"Max Predicted: *{forecast_data['predicted_kwh'].max():.2f} kWh*")

# ----------------------------
# 💡 AI RECOMMENDATIONS
# ----------------------------
elif view == "Recommendations":
    st.title("💡 AI-Generated Energy Recommendations")
    last_24h = df_hourly.tail(24)
    summary = f"""
    Summary of the last 24 hours:

    - Average Usage: {last_24h['usage_kwh'].mean():.2f} kWh  
    - Peak Usage: {last_24h['usage_kwh'].max():.2f} kWh  
    - Minimum Usage: {last_24h['usage_kwh'].min():.2f} kWh
    """
    st.markdown(summary)

    if st.button("✨ Generate AI Tips"):
        with st.spinner("Thinking..."):
            try:
                tips = generate_recommendation(summary)
                st.success("✅ Recommendations Generated!")
                st.markdown(tips)
            except Exception as e:
                st.error(f"⚠ Gemini API Error: {str(e)}")