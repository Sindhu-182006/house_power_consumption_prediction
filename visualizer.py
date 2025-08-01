import plotly.express as px

def usage_line_chart(df):
    fig = px.line(df, x='timestamp', y='usage_kwh', title='Energy Usage Over Time')
    return fig