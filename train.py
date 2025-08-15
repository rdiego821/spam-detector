# train.py
# Entrena un detector de SPAM con:
#   - scikit-learn: TF-IDF + MultinomialNB
#   - PyTorch: MLP sencillo sobre TF-IDF
# Guarda modelos y vectorizador en /models

import os
import io
import zipfile
import random
import requests
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset

# ----------------------------
# Configuración y utilidades
# ----------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

UCI_ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
RAW_FILE_NAME = "SMSSpamCollection"  # nombre dentro del zip
LOCAL_RAW_PATH = DATA_DIR / RAW_FILE_NAME

def download_dataset() -> Path:
    """Descarga el dataset SMS Spam Collection de UCI y lo deja en data/SMSSpamCollection."""
    if LOCAL_RAW_PATH.exists():
        print(f"[INFO] Dataset ya existe en {LOCAL_RAW_PATH}")
        return LOCAL_RAW_PATH

    print("[INFO] Descargando dataset (UCI)...")
    r = requests.get(UCI_ZIP_URL, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(DATA_DIR)
    if not LOCAL_RAW_PATH.exists():
        raise FileNotFoundError("No se encontró SMSSpamCollection tras extraer el zip.")
    print(f"[OK] Dataset guardado en {LOCAL_RAW_PATH}")
    return LOCAL_RAW_PATH

def load_dataset(path: Path) -> pd.DataFrame:
    """Carga dataset tabulado (label \\t text). Etiquetas: ham/spam."""
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], quoting=3, encoding="utf-8")
    # Normaliza etiquetas a 0/1
    df["y"] = (df["label"] == "spam").astype(int)
    df = df[["text", "y"]].dropna()
    return df

def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide en train/valid/test con estratificación 80/10/10."""
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["y"])
    valid_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED, stratify=temp_df["y"])
    return train_df, valid_df, test_df

# ----------------------------
# Modelo scikit-learn
# ----------------------------

def train_sklearn(train_df, valid_df, max_features=5000):
    print("\n[SKLEARN] Entrenando TF-IDF + MultinomialNB...")
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            max_features=max_features,
            ngram_range=(1, 2),
            strip_accents="unicode"
            # NOTA: no aplicamos stop_words para no depender del idioma
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])
    clf.fit(train_df["text"], train_df["y"])
    # Validación
    y_pred = clf.predict(valid_df["text"])
    print("[SKLEARN] Métricas (valid):")
    print(classification_report(valid_df["y"], y_pred, target_names=["ham", "spam"], digits=4))
    acc = accuracy_score(valid_df["y"], y_pred)
    f1 = f1_score(valid_df["y"], y_pred)
    print(f"[SKLEARN] Accuracy: {acc:.4f} | F1: {f1:.4f}")
    # Guarda
    sk_path = MODELS_DIR / "sklearn_tfidf_nb.joblib"
    joblib.dump(clf, sk_path)
    print(f"[OK] Modelo sklearn guardado en {sk_path}")
    return clf

# ----------------------------
# Modelo PyTorch (MLP)
# ----------------------------

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden1=256, hidden2=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 2)  # 2 clases: ham/spam
        )

    def forward(self, x):
        return self.net(x)

def train_pytorch(vectorizer: TfidfVectorizer, train_df, valid_df, epochs=8, batch_size=64, lr=1e-3):
    print("\n[PYTORCH] Preparando datos TF-IDF para MLP...")
    X_train = vectorizer.transform(train_df["text"])
    X_valid = vectorizer.transform(valid_df["text"])

    # Convertimos a tensores densos (con max_features=5000 es manejable)
    X_train = torch.tensor(X_train.toarray(), dtype=torch.float32)
    X_valid = torch.tensor(X_valid.toarray(), dtype=torch.float32)
    y_train = torch.tensor(train_df["y"].values, dtype=torch.long)
    y_valid = torch.tensor(valid_df["y"].values, dtype=torch.long)

    train_ds = TensorDataset(X_train, y_train)
    valid_ds = TensorDataset(X_valid, y_valid)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(input_dim=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_valid_f1 = 0.0
    best_path = MODELS_DIR / "pytorch_mlp.pt"

    print(f"[PYTORCH] Entrenando en {device}...")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validación
        model.eval()
        all_pred = []
        all_true = []
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb = xb.to(device)
                logits = model(xb)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_pred.extend(preds.tolist())
                all_true.extend(yb.numpy().tolist())

        acc = accuracy_score(all_true, all_pred)
        f1 = f1_score(all_true, all_pred)
        print(f"[PYTORCH] Epoch {epoch}: loss={epoch_loss/len(train_loader):.4f} | acc={acc:.4f} | f1={f1:.4f}")

        if f1 > best_valid_f1:
            best_valid_f1 = f1
            torch.save({
                "model_state": model.state_dict(),
                "input_dim": X_train.shape[1]
            }, best_path)
            print(f"[OK] Nuevo mejor modelo guardado en {best_path} (F1={best_valid_f1:.4f})")

    # También guardamos el vectorizador para predicción posterior
    vec_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vec_path)
    print(f"[OK] Vectorizador guardado en {vec_path}")

def evaluate_on_test(clf, test_df):
    print("\n[SKLEARN] Evaluación final en TEST:")
    y_pred = clf.predict(test_df["text"])
    print(classification_report(test_df["y"], y_pred, target_names=["ham", "spam"], digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(test_df["y"], y_pred))

# ----------------------------
# Main
# ----------------------------

def main():
    # 1) Descarga y carga de datos
    download_dataset()
    df = load_dataset(LOCAL_RAW_PATH)
    print(df.head())
    print(df["y"].value_counts(normalize=True))

    # 2) Splits
    train_df, valid_df, test_df = split_data(df)
    print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")

    # 3) SKLEARN baseline
    sklearn_model = train_sklearn(train_df, valid_df, max_features=5000)

    # 4) PYTORCH MLP usando el TF-IDF del pipeline sklearn
    vectorizer: TfidfVectorizer = sklearn_model.named_steps["tfidf"]
    train_pytorch(vectorizer, train_df, valid_df, epochs=8, batch_size=64, lr=1e-3)

    # 5) Evaluación final en TEST para sklearn
    evaluate_on_test(sklearn_model, test_df)

if __name__ == "__main__":
    main()
