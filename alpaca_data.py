import os
import pandas as pd

from datetime import datetime, timezone

from dotenv import load_dotenv
from pathlib import Path

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

load_dotenv()

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
DATA_FEED = os.getenv("ALPACA_DATA_FEED", "iex")

if not API_KEY or not SECRET_KEY:
    raise ValueError("Missing Alpaca API credentials")

client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

# stock_ids: List of stock ids e.g. ["SPY", "AAPL"]
# overwrite: optional, will refetch data via API call even if already have data
# start_date: tuple (year, month, day)
# end_date:   tuple (yyyy, month, day)
def get_5min_data(stock_ids, overwrite=False, start_date=None, end_date=None):

    output_dir = Path("data/alpaca_raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    stocks_to_download = []
    # Filter out stocks that already exist

    for stock in stock_ids:
        path = output_dir / f"{stock}_5min.csv"

        if path.exists() and not overwrite:
            data[stock] = pd.read_csv(path)
            print(f"Loaded {stock} from cache: {len(data[stock])} rows")
        else:
            stocks_to_download.append(stock)

    if not stocks_to_download:
        return data

    if start_date is None or end_date is None:
        print("No date range provided")
        return data

    start_y, start_m, start_d = start_date
    end_y, end_m, end_d = end_date
    request = StockBarsRequest(
        symbol_or_symbols=stock_ids,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=datetime(start_y, start_m, start_d, tzinfo=timezone.utc),
        end=datetime(end_y, end_m, end_d, tzinfo=timezone.utc),
        feed=DataFeed(DATA_FEED),
    )

    bars = client.get_stock_bars(request)
    df = bars.df

    if df.empty:
        print("No data returned.")
        return

    # Separate and save each stock
    for stock in stock_ids:
        try:
            stock_df = df.loc[stock].reset_index()

            path = output_dir / f"{stock}_5min.csv"
            stock_df.to_csv(path, index=False)

            data[stock] = stock_df

            print(f"Downloaded {stock}: {len(stock_df)} rows")

        except KeyError:
            print(f"No data returned for {stock}")

    return data
