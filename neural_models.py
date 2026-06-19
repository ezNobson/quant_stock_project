"""
neural_models.py
----------------
Modele sieci neuronowych do przewidywania zmienności rynku
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
import warnings
warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[!] PyTorch niedostępny – modele neuronowe wyłączone.")

    class DummyNN:
        class Module:
            pass
    nn = DummyNN()


# ─── Przygotowanie danych sekwencyjnych ──────────────────────────────────────

def make_features(log_ret: pd.Series) -> pd.DataFrame:
    """Tworzy cechy (features) z historycznych stóp zwrotu."""
    df = pd.DataFrame({"ret": log_ret})
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f"ret_lag{lag}"]   = df["ret"].shift(lag)
        df[f"vol{lag}"]       = df["ret"].shift(1).rolling(lag).std()

    df["momentum_5"]  = df["ret"].shift(1).rolling(5).sum()
    df["momentum_20"] = df["ret"].shift(1).rolling(20).sum()
    
    # Usuwamy pierwsze 20 wierszy ze względu na opóźnienia i wypełniamy pozostałe ew. braki
    return df.iloc[20:].fillna(0)


def create_sequences(X: np.ndarray, y: np.ndarray, seq_len=20):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def split_data(df: pd.DataFrame, target_col="ret",
               train_frac=0.7, val_frac=0.15, seq_len=20):
    feature_cols = [c for c in df.columns if c != target_col]
    X_raw = df[feature_cols].values
    y_raw = df[target_col].values

    n     = len(X_raw)
    n_tr  = int(n * train_frac)
    n_val = int(n * (train_frac + val_frac))

    # Zabezpieczenie przed pustym zbiorem
    if n_tr == 0:
        return (np.array([]), np.array([])), (np.array([]), np.array([])), (np.array([]), np.array([])), None

    scaler = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_raw[:n_tr])
    X_val_s  = scaler.transform(X_raw[n_tr:n_val]) if n_val > n_tr else np.array([])
    X_test_s = scaler.transform(X_raw[n_val:]) if n > n_val else np.array([])

    X_tr,  y_tr  = create_sequences(X_tr_s,   y_raw[:n_tr],  seq_len)
    X_val, y_val = create_sequences(X_val_s,  y_raw[n_tr:n_val], seq_len) if len(X_val_s) > seq_len else (np.array([]), np.array([]))
    X_te,  y_te  = create_sequences(X_test_s, y_raw[n_val:], seq_len) if len(X_test_s) > seq_len else (np.array([]), np.array([]))

    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler


# ─── Modele PyTorch ──────────────────────────────────────────────────────────

class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        if not TORCH_AVAILABLE:
            return
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out


class MockHistory:
    """Klasa naśladująca obiekt history z TensorFlow do rysowania wykresów w notatniku"""
    def __init__(self, history_dict):
        self.history = history_dict


def train_lstm(log_ret: pd.Series, ticker: str, epochs=50, batch_size=32, seq_len=20):
    if not TORCH_AVAILABLE:
        print(f"[!] Pomijam trenowanie LSTM dla {ticker} – brak PyTorch.")
        return None, None, None

    df = make_features(log_ret)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler = split_data(df, seq_len=seq_len)

    if scaler is None or len(X_tr) == 0:
        print(f"[!] Błąd: Za mało danych do trenowania LSTM dla {ticker}.")
        return None, None, None

    print(f"\n[{ticker}] LSTM (PyTorch) – train={X_tr.shape}, val={X_val.shape}, test={X_te.shape}")

    X_tr_t  = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t  = torch.tensor(y_tr, dtype=torch.float32).view(-1, 1)
    
    train_data   = TensorDataset(X_tr_t, y_tr_t)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False)

    model = LSTMRegressor(input_dim=X_tr.shape[2], hidden_dim=64, num_layers=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    best_model_state = None
    
    loss_history = []
    val_loss_history = []
    
    has_val = len(X_val) > 0
    if has_val:
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

    # Pętla treningowa
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(bx)
        epoch_loss /= len(train_data)

        # Ewaluacja na zbiorze walidacyjnym
        model.eval()
        val_loss = epoch_loss
        if has_val:
            with torch.no_grad():
                val_preds = model(X_val_t)
                val_loss  = criterion(val_preds, y_val_t).item()

        loss_history.append(epoch_loss)
        val_loss_history.append(val_loss)

        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    # Przywracamy wagi z najlepszej epoki
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Predykcja na zbiorze testowym
    model.eval()
    has_test = len(X_te) > 0
    if has_test:
        X_te_t = torch.tensor(X_te, dtype=torch.float32)
        y_te_t = torch.tensor(y_te, dtype=torch.float32).view(-1, 1)
        with torch.no_grad():
            y_pred = model(X_te_t).numpy().flatten()
            y_te_np = y_te_t.numpy().flatten()
        rmse = np.sqrt(mean_squared_error(y_te_np, y_pred))
        dir_acc = np.mean(np.sign(y_pred) == np.sign(y_te_np))
    else:
        y_pred = np.array([])
        y_te_np = np.array([])
        rmse = 0.0
        dir_acc = 0.0

    print(f"  Test RMSE: {rmse:.5f}  |  Directional Accuracy: {dir_acc:.2%}")
    
    mock_history = MockHistory({"loss": loss_history, "val_loss": val_loss_history})
    return model, mock_history, {"rmse": rmse, "directional_accuracy": dir_acc, "y_test": y_te_np, "y_pred": y_pred}
