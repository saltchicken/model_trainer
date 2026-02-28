import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_model(df: pd.DataFrame) -> RandomForestClassifier:
    """Trains a Random Forest model on the prepared dataframe."""
    
    features = ['SMA_10', 'SMA_50', 'Momentum_5']
    X = df[features]
    y = df['Target']
    
    # Chronological split for financial time series
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model trained! Out-of-sample accuracy: {accuracy:.2f}")
    
    return model

def save_model(model: RandomForestClassifier, path: str):
    """Saves the scikit-learn model to disk."""
    joblib.dump(model, path)
    print(f"Model saved to {path}")

def load_model(path: str) -> RandomForestClassifier:
    """Loads the scikit-learn model from disk."""
    return joblib.load(path)