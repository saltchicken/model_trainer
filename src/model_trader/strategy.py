from lumibot.strategies.strategy import Strategy
from .model import TradingModel
import pandas as pd

class MLStrategy(Strategy):
    def initialize(self, symbol, training_data: pd.DataFrame = None):
        """
        ‼️ Strategy setup. Runs once when the bot starts.
        """
        self.symbol = symbol
        self.sleeptime = "1D"
        

        self.model = TradingModel()
        
        if training_data is not None and not training_data.empty:
            self.log_message("Training initial model on historical Alpaca data...")
            self.model.train(training_data)

    def on_trading_iteration(self):
        """
        ‼️ Core trading logic executed every iteration (defined by self.sleeptime)
        """
        # Fetch recent data to make a prediction
        recent_bars = self.get_historical_prices(self.symbol, 100, "day")
        if recent_bars is None or len(recent_bars.df) == 0:
            self.log_message("Not enough data to make a prediction.")
            return

        df = recent_bars.df
        

        prediction = self.model.predict(df)
        
        current_position = self.get_position(self.symbol)
        
        if prediction == 1: # Model predicts upward movement
            if current_position is None:

                cash = self.cash
                last_price = self.get_last_price(self.symbol)
                quantity = cash // last_price
                
                if quantity > 0:
                    order = self.create_order(self.symbol, quantity, "buy")
                    self.submit_order(order)
                    self.log_message(f"Buy predicted! Buying {quantity} shares of {self.symbol}.")
        
        elif prediction == 0: # Model predicts downward movement
            if current_position is not None:

                self.sell_all()
                self.log_message(f"Sell predicted! Liquidating {self.symbol} position.")
