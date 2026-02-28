import os
from dotenv import load_dotenv


load_dotenv()

class Config:
    # Alpaca Data API credentials
    ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
    ALPACA_SECRET_KEY = os.getenv("ALPACA_API_SECRET", "")
    

    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        raise ValueError("‼️ Missing Alpaca API or Secret Key. Please verify they are set in your .env file!")

    # Interactive Brokers configuration
    IBKR_IP = os.getenv("IBKR_IP", "127.0.0.1")
    IBKR_PORT = int(os.getenv("IBKR_PORT", 7497)) # 7497 is standard for IBKR Paper Trading, 7496 for Live
    IBKR_CLIENT_ID = int(os.getenv("IBKR_CLIENT_ID", 123))

    # Model settings
    MODEL_PATH = os.getenv("MODEL_PATH", "sp500_rf_model.joblib")
    SYMBOL = "SPY"