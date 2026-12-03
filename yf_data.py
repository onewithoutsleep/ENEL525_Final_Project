from pathlib import Path
import os
import pandas as pd
import yfinance as yf
import numpy as np
from arch import arch_model

START_DATE = "2014-01-01"
END_DATE = "2026-12-01"  # Exclusive, includes Nov 30

# download weekly data if not already downloaded
# it downloads data from 2014-01-01 to 2026-11-30 inclusive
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
        auto_adjust=True,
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


def add_garch_predictions(daily, min_train=252, refit_every=21):

    daily = daily.copy()
    daily["garch_pred_rv_5d"] = np.nan

    for ticker in daily["ticker"].unique():

        mask = daily["ticker"] == ticker

        stock = daily.loc[mask].sort_values("date").copy()

        # Calculate daily log returns, matching target_rv_5d
        returns = np.log(stock["close"] / stock["close"].shift(1)) * 100

        returns = returns.reset_index(drop=True)

        omega = alpha = beta = None
        variance = None

        predictions = np.full(len(stock), np.nan)

        for i in range(min_train, len(stock)):

            # Re-estimate GARCH parameters periodically
            if omega is None or (i - min_train) % refit_every == 0:

                historical_returns = returns.iloc[:i + 1].dropna()

                try:
                    model = arch_model(
                        historical_returns,
                        mean="Zero",
                        vol="GARCH",
                        p=1,
                        q=1,
                        dist="t"
                    )

                    result = model.fit(disp="off")

                    params = result.params

                    omega = params["omega"]
                    alpha = params["alpha[1]"]
                    beta = params["beta[1]"]

                    # Latest conditional variance
                    variance = result.conditional_volatility.iloc[-1] ** 2

                except Exception:
                    omega = alpha = beta = variance = None
                    continue

            else:
                # Update today's conditional variance using
                # yesterday's observed return
                previous_return = returns.iloc[i]

                if pd.isna(previous_return):
                    continue

                variance = (
                    omega
                    + alpha * previous_return ** 2
                    + beta * variance
                )

            if variance is None or variance <= 0:
                continue

            # Forecast next five trading days
            # First day uses today's observed return
            next_variance = (
                omega
                + alpha * returns.iloc[i] ** 2
                + beta * variance
            )

            forecast_variances = [next_variance]

            # Subsequent days use expected squared returns = variance
            for _ in range(1, 5):
                next_variance = (
                    omega
                    + (alpha + beta) * next_variance
                )

                forecast_variances.append(next_variance)

            # Convert percentage volatility back to decimal units
            predictions[i] = np.sqrt(
                sum(forecast_variances)
            ) / 100

        daily.loc[mask, "garch_pred_rv_5d"] = predictions

        print(f"GARCH completed: {ticker}")

    return daily


# this creates daily data set saving the following data as columns for each day
# return_1d (daily close to close return)
# return_5d
# return_21d
# return_63d
# return_252d
# vol_5d
# vol_21d
# vol_63d
# vol_252d
# high
# low
# open
# close
def create_daily_dataset(data, save_data=False, use_saved_garch=True):

    daily_dfs = []

    output_dir = Path("data/calcs")
    output_path = output_dir / "daily_dataset.csv"

    # Load previously calculated GARCH predictions
    saved_garch = None

    if use_saved_garch and output_path.exists():
        saved_data = pd.read_csv(output_path)
        saved_garch = saved_data[
            ["date", "ticker", "garch_pred_rv_5d"]
        ].copy()

        saved_garch["date"] = pd.to_datetime(saved_garch["date"])

    for ticker, df in data.items():

        stock = df.copy()
        stock["Date"] = pd.to_datetime(stock["Date"])
        stock = stock.sort_values("Date").reset_index(drop=True)

        for col in ["Open", "High", "Low", "Close"]:
            stock[col] = pd.to_numeric(stock[col], errors="coerce")

        open_price = stock["Open"]
        high = stock["High"]
        low = stock["Low"]
        close = stock["Close"]

        # Daily log returns
        returns = np.log(close / close.shift(1))

        # Future 5-day realized volatility
        future_variance = sum(
            returns.shift(-i) ** 2
            for i in range(1, 6)
        )

        target_rv_5d = np.sqrt(future_variance)

        daily = pd.DataFrame({
            "date": stock["Date"],
            "ticker": ticker,

            "return_1d": close.pct_change(1),
            "return_5d": close.pct_change(5),
            "return_21d": close.pct_change(21),
            "return_63d": close.pct_change(63),
            "return_252d": close.pct_change(252),

            "vol_5d": returns.rolling(5).std(),
            "vol_21d": returns.rolling(21).std(),
            "vol_63d": returns.rolling(63).std(),
            "vol_252d": returns.rolling(252).std(),

            "high": high,
            "low": low,
            "open": open_price,
            "close": close,

            "target_rv_5d": target_rv_5d,

            "21d_ave_pred_rv_5d": returns.rolling(21).std(),
        })

        daily_dfs.append(daily)

    daily = pd.concat(daily_dfs, ignore_index=True)

    # Add GARCH predictions
    if saved_garch is not None:

        daily = daily.merge(
            saved_garch,
            on=["date", "ticker"],
            how="left"
        )

        # Calculate GARCH only for missing predictions
        if daily["garch_pred_rv_5d"].isna().any():

            print("Calculating missing GARCH predictions...")

            daily = daily.drop(
                columns=["garch_pred_rv_5d"]
            )

            daily = add_garch_predictions(daily)

        else:
            print("Using saved GARCH predictions. Skipping GARCH calculation.")

    else:
        print("No saved GARCH predictions found. Calculating GARCH...")

        daily = add_garch_predictions(daily)

    # Clean data
    daily = daily.replace([np.inf, -np.inf], np.nan)
    daily = daily.dropna().reset_index(drop=True)

    daily = daily.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    if save_data:
        output_dir.mkdir(parents=True, exist_ok=True)
        daily.to_csv(output_path, index=False)

    return daily
