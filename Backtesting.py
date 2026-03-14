from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import random
import math
import json
import plotly
import plotly.graph_objs as go
from datetime import datetime, timedelta

app = Flask(__name__)

def generate_price_data(start_price=100, days=100, volatility=0.01, upward_drift=0.0001):
    prices = [start_price]
    current_price = start_price
    for _ in range(days - 1):
        change_percent = random.normalvariate(upward_drift, volatility)
        current_price = max(current_price * (1 + change_percent), 1.0)
        prices.append(current_price)
    return prices

def calculate_sma(prices, period):
    sma = [None] * (period - 1)
    for i in range(period - 1, len(prices)):
        sma.append(sum(prices[i - period + 1:i + 1]) / period)
    return sma

def calculate_ema(prices, period, smoothing=2):
    ema = [None] * (period - 1)
    first = sum(prices[:period]) / period
    ema.append(first)
    multiplier = smoothing / (period + 1)
    for i in range(period, len(prices)):
        ema.append((prices[i] - ema[-1]) * multiplier + ema[-1])
    return ema

def backtest_strategy(prices, short_period=10, long_period=30, initial_capital=10000, stop_loss_percent=5, use_ema=False):
    if use_ema:
        short_ma = calculate_ema(prices, short_period)
        long_ma = calculate_ema(prices, long_period)
    else:
        short_ma = calculate_sma(prices, short_period)
        long_ma = calculate_sma(prices, long_period)

    capital = initial_capital
    shares = 0
    in_position = False
    entry_price = 0
    stop_loss_price = 0

    trades = []
    portfolio_values = [initial_capital]
    positions = [0]
    max_value = initial_capital
    max_drawdown = 0
    drawdowns = [0]

    start_day = max(short_period, long_period) - 1
    day = start_day

    while day < len(prices) - 1:
        price = prices[day]
        next_price = prices[day + 1]

        value = capital + (shares * price if in_position else 0)
        max_value = max(max_value, value)
        drawdown = (max_value - value) / max_value * 100
        max_drawdown = max(max_drawdown, drawdown)

        portfolio_values.append(value)
        drawdowns.append(drawdown)

        if day > long_period - 1:
            buy = short_ma[day - 1] <= long_ma[day - 1] and short_ma[day] > long_ma[day]
            sell = short_ma[day - 1] >= long_ma[day - 1] and short_ma[day] < long_ma[day]

            if buy and not in_position:
                shares = math.floor(capital / next_price)
                if shares > 0:
                    entry_price = next_price
                    capital -= shares * entry_price
                    in_position = True
                    stop_loss_price = entry_price * (1 - stop_loss_percent / 100)

            elif in_position and (sell or next_price <= stop_loss_price):
                capital += shares * next_price
                trades.append({
                    "entry_price": entry_price,
                    "exit_price": next_price,
                    "shares": shares,
                    "profit": (next_price - entry_price) * shares
                })
                shares = 0
                in_position = False

        positions.append(1 if in_position else 0)
        day += 1

    final_value = capital + (shares * prices[-1] if in_position else 0)
    total_return = (final_value / initial_capital - 1) * 100

    wins = [t for t in trades if t["profit"] > 0]
    losses = [t for t in trades if t["profit"] < 0]

    return {
        "final_value": final_value,
        "total_return": total_return,
        "trades": trades,
        "portfolio": portfolio_values,
        "drawdowns": drawdowns,
        "max_drawdown": max_drawdown,
        "win_rate": len(wins) / len(trades) * 100 if trades else 0
    }

def create_dates(n):
    end = datetime.now()
    start = end - timedelta(days=n)
    return [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]

def create_chart(x, y, name):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name))
    return fig

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/backtest", methods=["POST"])
def run_backtest():
    data = request.get_json()
    prices = generate_price_data(
        start_price=float(data.get("start_price", 100)),
        days=int(data.get("days", 100)),
        volatility=float(data.get("volatility", 0.015))
    )

    results = backtest_strategy(
        prices,
        short_period=int(data.get("short_period", 10)),
        long_period=int(data.get("long_period", 30)),
        initial_capital=float(data.get("initial_capital", 10000)),
        stop_loss_percent=float(data.get("stop_loss", 5)),
        use_ema=data.get("ma_type", "sma") == "ema"
    )

    dates = create_dates(len(prices))
    price_chart = create_chart(dates, prices, "Price")
    equity_chart = create_chart(dates[:len(results["portfolio"])], results["portfolio"], "Equity")
    drawdown_chart = create_chart(dates[:len(results["drawdowns"])], [-d for d in results["drawdowns"]], "Drawdown")

    return jsonify({
        "metrics": {
            "final_value": results["final_value"],
            "total_return": results["total_return"],
            "max_drawdown": results["max_drawdown"],
            "win_rate": results["win_rate"]
        },
        "charts": {
            "price": json.dumps(price_chart, cls=plotly.utils.PlotlyJSONEncoder),
            "equity": json.dumps(equity_chart, cls=plotly.utils.PlotlyJSONEncoder),
            "drawdown": json.dumps(drawdown_chart, cls=plotly.utils.PlotlyJSONEncoder)
        }
    })

if __name__ == "__main__":
    app.run(debug=True)
