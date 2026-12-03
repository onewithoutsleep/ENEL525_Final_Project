#from alpaca_data import get_5min_data
import numpy as np
import pandas as pd
from yf_data import get_10y_data, calc_weekly_volatilities_simple

def main():

    tickers = input("Enter ticker symbols (e.g. SPY, AAPL, MSFT): ")
    tickers = tickers.upper().replace(",", " ").split()
    print("Downloading...")
    data = get_10y_data(tickers)
    print("Data Downloaded")
    calc_weekly_volatilities_simple(data)
    print("done")

if __name__ == "__main__":
    main()
















# What we have do decide
# 1. Historical date range
# 2. What is defined as next day volatility
#   a. is it anualized? (multiply by root(252))
#   b. is it close to close, is it 5 min intervals, is it averaged 5 min intervals
#   c. what other models currently predict this (GARCH, etc.)
#      i. what do these predict (they must be the same as our model if we are to compare)
#     ii. are we using any others?
# 3. Thus, how frequent do we need data, 5 min, daily?
#   a. which do we need: high, low or close?
# 4. what data is our model going to take?
#   a. this can change, but at least initially what will we give it?
#      i. frequency: daily? minuitely? hourly?
#     ii. number of previous days: 10? 20? year? 5 years?
#    iii. more data means more training time, but possibly more accurate result.
#
# 5. secondary decisions:
#   a. what about 20 day volatility? will we calculate this based on close to close?
#       i. is this prediction for next day volatility too? is this useful?