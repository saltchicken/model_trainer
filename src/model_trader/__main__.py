import os
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Alpaca API for data
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

# Lumibot components
from lumibot.traders import Trader
from lumibot.brokers import InteractiveBrokers
from lumibot.backtesting import PandasDataBacktesting
from lumibot.entities import Asset, Data


from .strategy import MLStrategy

# Load environment variables
load_dotenv()


ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "your_alpaca_key")
ALPACA_SECRET_KEY = os.getenv("ALPACA_API_SECRET", "your_alpaca_secret")


IBKR_CONFIG = {
    "IP": "127.0.0.1",
    "SOCKET_PORT": 7497,
    "CLIENT_ID": 1
}

def fetch_alpaca_data(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """
    ‼️ Fetch historical data using alpaca-py to feed the model and backtester
    """
    client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
    request_params = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame.Day,
        start=start,
        end=end
    )
    bars = client.get_stock_bars(request_params)
    if bars.df.empty:
        return pd.DataFrame()
        
    df = bars.df.loc[symbol].copy()
    
    # Lumibot's PandasDataBacktesting requires lowercase columns
    df.index.name = "datetime"
    df.rename(columns=lambda x: x.lower(), inplace=True)
    return df

def run_backtest(symbol: str):
    """
    ‼️ Run the backtest using data fetched exclusively from Alpaca
    """
    print(f"Fetching Alpaca data for backtesting {symbol}...")
    end_date = datetime.now() - timedelta(days=1)
    start_date = end_date - timedelta(days=365) # 1 year of data
    

    df_data = fetch_alpaca_data(symbol, start_date, end_date)
    
    if df_data.empty:
        print("Failed to fetch data from Alpaca.")
        return

    # Split data: First 6 months for training, last 6 months for backtesting
    split_idx = len(df_data) // 2
    df_train = df_data.iloc[:split_idx]
    df_backtest = df_data.iloc[split_idx:]

    print("Running backtest...")
    

    asset = Asset(symbol=symbol, asset_type="stock")
    data_obj = Data(asset, df_backtest, timestep="day")

    MLStrategy.backtest(
        PandasDataBacktesting,
        df_backtest.index.min().to_pydatetime(),
        df_backtest.index.max().to_pydatetime(),
        pandas_data={asset: data_obj},
        parameters={"symbol": symbol, "training_data": df_train}
    )

def run_live(symbol: str):
    """
    ‼️ Run the strategy live/paper using Interactive Brokers
    """
    print(f"Starting IBKR Trader for {symbol}...")
    
    # Fetch initial training data from Alpaca before going live
    start_date = datetime.now() - timedelta(days=180)
    end_date = datetime.now() - timedelta(days=1)
    df_train = fetch_alpaca_data(symbol, start_date, end_date)


    broker = InteractiveBrokers(IBKR_CONFIG)
    
    strategy = MLStrategy(
        broker=broker,
        parameters={"symbol": symbol, "training_data": df_train}
    )

    trader = Trader()
    trader.add_strategy(strategy)
    trader.run_all()

if __name__ == "__main__":
    SYMBOL = "MSFT"
    

    IS_BACKTESTING = True 

    if IS_BACKTESTING:
        run_backtest(SYMBOL)
    else:
        run_live(SYMBOL)
