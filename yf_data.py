from pathlib import Path
import os
import pandas as pd
import yfinance as yf
import numpy as np

START_DATE = "2015-01-01"
END_DATE = "2026-12-01"  # Exclusive, includes Nov 30

# download weekly data if not already downloaded
def get_10y_data(stock_ids, overwrite=False):
    output_dir = Path("data/yfinance_raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    stocks_to_download = []

    # Check cache
    for stock in stock_ids:
        path = output_dir / f"{stock}_1d.csv"

        if path.exists() and not overwrite:
            data[stock] = pd.read_csv(path)
            print(f"Loaded {stock} from cache: {len(data[stock])} rows")
        else:
            stocks_to_download.append(stock)

    if not stocks_to_download:
        return data

    # Download only missing stocks
    df = yf.download(
        tickers=stocks_to_download,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=False,
        actions=False,
        prepost=False,
        progress=False,
        group_by="ticker",
        multi_level_index=True
    )

    if df.empty:
        print("No data returned.")
        return data

    # Separate and save each stock
    for stock in stocks_to_download:
        try:
            stock_df = df[stock].copy()

            # Keep only daily OHLC
            stock_df = stock_df[["Open", "High", "Low", "Close"]]

            stock_df = stock_df.dropna()
            stock_df = stock_df.reset_index()

            path = output_dir / f"{stock}_1d.csv"
            stock_df.to_csv(path, index=False)

            data[stock] = stock_df

            print(f"Downloaded {stock}: {len(stock_df)} rows")

        except (KeyError, TypeError):
            print(f"No data returned for {stock}")

    return data


# calculate weekly volatilities and store in file if we dont have it
# this one is a simple close to close

def calc_weekly_volatilities_simple(data):
    output_dir = Path("data/calcs")
    output_dir.mkdir(parents=True, exist_ok=True)

    volatility_data = {}

    for stock, df in data.items():

        # Prepare daily closing prices
        stock_df = df.copy()
        stock_df["Date"] = pd.to_datetime(stock_df["Date"])
        stock_df = stock_df.sort_values("Date")
        stock_df = stock_df.set_index("Date")

        close = pd.to_numeric(stock_df["Close"], errors="coerce")
        close = close.where(close > 0)  # Filter out non-positive values

        # Calculate daily log returns
        daily_returns = np.log(close / close.shift(1))

        # Calculate squared daily returns
        squared_returns = daily_returns ** 2

        # Sum squared returns within each Friday-ending week
        next_5d_variance = squared_returns.rolling(window=5).sum().shift(-5)  # Shift to align with the last day of the week

        # Weekly realized volatility
        next_5d_volatility = np.sqrt(next_5d_variance)  

        # Create output DataFrame
        vol_df = pd.DataFrame({
            "Date": stock_df.index,
            "Next_5d_Volatility": next_5d_volatility
        })

        vol_df = vol_df.dropna().reset_index(drop=True)

        # Save
        path = output_dir / f"{stock}_volatility.csv"
        vol_df.to_csv(path, index=False)

        volatility_data[stock] = vol_df

        print(f"Calculated {stock} volatility: {len(vol_df)} daily target rows")

    return volatility_data
