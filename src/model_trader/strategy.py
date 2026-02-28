import pandas as pd
from lumibot.strategies.strategy import Strategy
from .config import Config


class MLStrategy(Strategy):
    def initialize(self):
        """Lumibot lifecycle method: Runs once when the strategy starts."""
        self.sleeptime = "1D" # Run once a day
        self.symbol = Config.SYMBOL
        

        self.model = self.parameters.get("model")
        if not self.model:
            raise ValueError("Trained ML model must be provided in strategy parameters!")

    def on_trading_iteration(self):
        """Lumibot lifecycle method: Core logic executed every iteration."""
        

        bars = self.get_historical_prices(self.symbol, 55, "day")
        df = bars.df
        
        if len(df) < 55:
            self.log_message("Not enough historical data to compute features yet.")
            return

        # Calculate features manually for the current iteration
        # (In a larger app, you might abstract this to share logic with data_fetcher.py)
        sma_10 = df['close'].rolling(window=10).mean().iloc[-1]
        sma_50 = df['close'].rolling(window=50).mean().iloc[-1]
        momentum_5 = (df['close'].iloc[-1] / df['close'].iloc[-6]) - 1
        
        # Prepare the feature array for sklearn
        current_features = pd.DataFrame([{
            'SMA_10': sma_10,
            'SMA_50': sma_50,
            'Momentum_5': momentum_5
        }])
        

        prediction = self.model.predict(current_features)[0]
        
        current_position = self.get_position(self.symbol)
        last_price = self.get_last_price(self.symbol)
        
        # Trading Logic based on ML output
        if prediction == 1:
            if not current_position:
                # Buy signal: Go long using available cash
                quantity = self.cash // last_price
                if quantity > 0:
                    order = self.create_order(self.symbol, quantity, "buy")
                    self.submit_order(order)
                    self.log_message(f"ML Predicted UP. Buying {quantity} shares of {self.symbol}.")
        else:
            if current_position:
                # Sell signal: Liquidate position
                self.sell_all()
                self.log_message(f"ML Predicted DOWN. Selling all shares of {self.symbol}.")