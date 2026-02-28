import argparse
from datetime import datetime, timedelta
from lumibot.traders import Trader
from lumibot.brokers import InteractiveBrokers
from lumibot.backtesting import YahooDataBacktesting


from .config import Config
from .data_fetcher import fetch_sp500_data, prepare_features
from .model_manager import train_model, save_model, load_model
from .strategy import MLStrategy


IB_CONFIG = {
    "IP": Config.IBKR_IP,
    "SOCKET_PORT": Config.IBKR_PORT,
    "CLIENT_ID": Config.IBKR_CLIENT_ID,
}

def train_pipeline():
    """Fetches Alpaca data, trains the model, and saves it."""
    print("Fetching historical data from Alpaca...")
    end_date = datetime.now() - timedelta(days=1)
    start_date = end_date - timedelta(days=365 * 5) # 5 years of training data
    

    raw_df = fetch_sp500_data(start_date, end_date)
    
    print(f"Data fetched! Total rows: {len(raw_df)}")
    print("Preparing features (calculating technicals for 500 stocks)...")
    features_df = prepare_features(raw_df)
    
    print(f"Training Random Forest model on {len(features_df)} samples...")
    model = train_model(features_df)
    
    save_model(model, Config.MODEL_PATH)

def backtest_pipeline():
    """Loads the model and runs a backtest."""
    print("Loading model...")
    model = load_model(Config.MODEL_PATH)
    
    start_date = datetime.now() - timedelta(days=365)
    end_date = datetime.now() - timedelta(days=1)
    

    MLStrategy.backtest(
        YahooDataBacktesting, # Using Yahoo for backtest pricing, model trained on Alpaca
        start_date,
        end_date,
        parameters={"model": model} 
    )

def live_pipeline():
    """Loads the model and connects to Interactive Brokers for live trading."""
    print("Loading model for LIVE trading...")
    model = load_model(Config.MODEL_PATH)
    
    broker = InteractiveBrokers(IB_CONFIG)
    strategy = MLStrategy(broker=broker, parameters={"model": model})
    
    trader = Trader()
    trader.add_strategy(strategy)
    
    print("Starting Lumibot live trading with IBKR...")
    trader.run_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Trader Bot (Alpaca Data -> IBKR Execution)")
    parser.add_argument("mode", choices=["train", "backtest", "live"], help="Execution mode")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_pipeline()
    elif args.mode == "backtest":
        backtest_pipeline()
    elif args.mode == "live":
        live_pipeline()