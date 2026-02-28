import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import numpy as np

class TradingModel:
    def __init__(self):

        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ‼️ Feature engineering: Modify this to add custom indicators (RSI, MACD, etc.)
        """
        df = df.copy()
        df['returns'] = df['close'].pct_change()
        df['sma_10'] = df['close'].rolling(window=10).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df.dropna(inplace=True)
        return df

    def train(self, df: pd.DataFrame):
        """
        ‼️ Train the model on historical data. 
        Target: 1 if next period's return is positive, else 0
        """
        df_features = self.prepare_features(df)
        if len(df_features) < 50:
            return # Not enough data

        # Shift returns to predict the *next* period
        df_features['target'] = (df_features['returns'].shift(-1) > 0).astype(int)
        df_features.dropna(inplace=True)

        features = df_features[['returns', 'sma_10', 'sma_50']]
        target = df_features['target']

        self.model.fit(features, target)
        self.is_trained = True

    def predict(self, df: pd.DataFrame) -> int:
        """
        ‼️ Predict the next market move based on recent data
        Returns: 1 for Buy/Hold, 0 for Sell/Flat
        """
        if not self.is_trained:
            return 0
            
        df_features = self.prepare_features(df)
        if len(df_features) == 0:
            return 0
            
        latest_features = df_features[['returns', 'sma_10', 'sma_50']].iloc[-1:]
        prediction = self.model.predict(latest_features)
        
        return int(prediction[0])