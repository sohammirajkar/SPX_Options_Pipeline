import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues

from flask import Flask, request, render_template, send_file
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yfinance as yf

app = Flask(__name__)


def fetch_yahoo_bars(symbol, interval, start_date, end_date):
    ticker = yf.Ticker(symbol)
    df = ticker.history(interval=interval, start=start_date, end=end_date)
    if df.empty:
        return None
    df.reset_index(inplace=True)
    df.rename(columns={
        "Date": "timestamp", "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume"
    }, inplace=True)
    return df


def plot_barchart(df, symbol, interval):
    if df is None or df.empty:
        return None
    plt.figure(figsize=(12,6))
    plt.bar(df["timestamp"], df["close"] - df["open"], bottom=df["open"],
            color=["g" if c >= 0 else "r" for c in (df["close"] - df["open"])], width=0.8)
    plt.plot(df["timestamp"], df["close"], color="black", linewidth=1, label="Close")
    plt.title(f"{symbol} {interval} Bars")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    filename = f"static/{symbol.replace('^','')}_{interval}_chart.png"
    plt.savefig(filename)
    plt.close()
    return filename


def monte_carlo_simulation(df, num_simulations=500, forecast_horizon=30):
    if df is None or df.empty:
        return None
    log_returns = np.log(1 + df["close"].pct_change().dropna())
    mu, sigma = log_returns.mean(), log_returns.std()
    last_price = df["close"].iloc[-1]
    simulation_results = []

    for _ in range(num_simulations):
        prices = [last_price]
        for _ in range(forecast_horizon):
            shock = np.random.normal(mu, sigma)
            price = prices[-1] * np.exp(shock)
            prices.append(price)
        simulation_results.append(prices)

    plt.figure(figsize=(12,6))
    for sim in simulation_results[:100]:
        plt.plot(sim, color="grey", alpha=0.1)
    plt.title(f"Monte Carlo Simulation ({num_simulations} runs, {forecast_horizon} days)")
    plt.xlabel("Days")
    plt.ylabel("Simulated Price")
    plt.tight_layout()
    filename = "static/monte_carlo_simulation.png"
    plt.savefig(filename)
    plt.close()
    return filename


@app.route("/", methods=["GET", "POST"])
def index():
    chart_file = None
    mc_file = None
    if request.method == "POST":
        symbol = request.form.get("symbol", "^GSPC")
        start = request.form.get("start", "2020-01-01")
        end = request.form.get("end", "2025-01-01")
        interval = request.form.get("interval", "1d")
        run_mc = request.form.get("montecarlo") == "on"

        df = fetch_yahoo_bars(symbol, interval, start, end)
        if df is not None:
            chart_file = plot_barchart(df, symbol, interval)
            if run_mc and interval == "1d":
                mc_file = monte_carlo_simulation(df)

    return render_template("index.html", chart=chart_file, mc=mc_file)


if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    # Create a minimal template if not exists
    if not os.path.exists("templates/index.html"):
        with open("templates/index.html", "w") as f:
            f.write("""<!DOCTYPE html>
<html>
<head>
  <title>SPX Options Pipeline</title>
</head>
<body>
  <h1>SPX Options Pipeline</h1>
  <form method=\"POST\">
    Symbol: <input type=\"text\" name=\"symbol\" value=\"^GSPC\"><br>
    Start Date: <input type=\"date\" name=\"start\" value=\"2020-01-01\"><br>
    End Date: <input type=\"date\" name=\"end\" value=\"2025-01-01\"><br>
    Interval: <select name=\"interval\">
      <option value=\"1d\">1 Day</option>
      <option value=\"1wk\">1 Week</option>
      <option value=\"1mo\">1 Month</option>
    </select><br>
    Run Monte Carlo? <input type=\"checkbox\" name=\"montecarlo\"><br>
    <input type=\"submit\" value=\"Generate\">
  </form>
  {% if chart %}
    <h2>Bar Chart</h2>
    <img src=\"/{{ chart }}\" width=\"800\">
  {% endif %}
  {% if mc %}
    <h2>Monte Carlo Simulation</h2>
    <img src=\"/{{ mc }}\" width=\"800\">
  {% endif %}
</body>
</html>""")
    app.run(debug=True)
