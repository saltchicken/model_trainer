import pandas as pd
import time 
import urllib.request
from datetime import datetime
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from .config import Config


def get_sp500_tickers() -> list:
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    

    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    html = urllib.request.urlopen(req).read()
    
    # Pass the raw HTML string to pandas instead of the URL
    tables = pd.read_html(html)
    df = tables[0]
    tickers = df['Symbol'].tolist()
    

    # Removing the dash replacement and just stripping whitespace to be safe.
    tickers = [str(ticker).strip() for ticker in tickers]
    
    return tickers


def fetch_sp500_data(start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """Fetches historical data for all S&P 500 stocks using alpaca-py."""
    client = StockHistoricalDataClient(Config.ALPACA_API_KEY, Config.ALPACA_SECRET_KEY)
    tickers = get_sp500_tickers()
    
    print(f"Fetching data for {len(tickers)} S&P 500 symbols. This may take a minute...")
    

    chunk_size = 100
    all_bars = []
    
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        request_params = StockBarsRequest(
            symbol_or_symbols=chunk,
            timeframe=TimeFrame.Day,
            start=start_date,
            end=end_date
        )
        bars = client.get_stock_bars(request_params)
        if not bars.df.empty:
            all_bars.append(bars.df)
        
        # Respect the API rate limits (Alpaca free tier allows 200 requests/min)
        time.sleep(0.5)
        
    df = pd.concat(all_bars)
    

    df = df.reset_index()
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates technical indicators for the ML model across multiple stocks."""
    data = df.copy()
    

    data['SMA_10'] = data.groupby('symbol')['close'].transform(lambda x: x.rolling(window=10).mean())
    data['SMA_50'] = data.groupby('symbol')['close'].transform(lambda x: x.rolling(window=50).mean())
    
    # Momentum (Close vs Close 5 days ago)
    data['Momentum_5'] = data.groupby('symbol')['close'].transform(lambda x: x / x.shift(5) - 1)
    
    # Target: 1 if next day's close is higher than today's, else 0
    data['Target'] = data.groupby('symbol')['close'].transform(lambda x: (x.shift(-1) > x).astype(int))
    
    return data.dropna()