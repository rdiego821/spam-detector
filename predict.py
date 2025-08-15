# predict.py
# Uso:
#   .\.venv\Scripts\activate
#   python predict.py --engine sklearn "Free entry in 2 a wkly comp to win prizes"
#   python predict.py --engine pytorch "Hola! Te ganaste un premio, haz clic aquí"

import argparse
from pathlib import Path
import joblib
import torch
import torch.nn as nn
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"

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
            nn.Linear(hidden2, 2)
        )

    def forward(self, x):
        return self.net(x)

def predict_sklearn(texts):
    model_path = MODELS_DIR / "sklearn_tfidf_nb.joblib"
    if not model_path.exists():
        raise FileNotFoundError("No se encontró models/sklearn_tfidf_nb.joblib. Ejecuta primero train.py")
    clf = joblib.load(model_path)
    preds = clf.predict(texts)
    probs = clf.predict_proba(texts)[:, 1]  # prob de spam
    labels = ["ham", "spam"]
    results = []
    for t, p, pr in zip(texts, preds, probs):
        results.append({
            "text": t,
            "pred": labels[int(p)],
            "spam_prob": float(pr)
        })
    return results

def predict_pytorch(texts):
    # Carga vectorizador y modelo
    vec_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    model_path = MODELS_DIR / "pytorch_mlp.pt"
    if not vec_path.exists() or not model_path.exists():
        raise FileNotFoundError("Faltan modelos de PyTorch/Vectorizador. Ejecuta primero train.py")

    vectorizer = joblib.load(vec_path)
    checkpoint = torch.load(model_path, map_location="cpu")
    input_dim = checkpoint["input_dim"]
    model = MLP(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    X = vectorizer.transform(texts).toarray().astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(X))
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
    labels = ["ham", "spam"]
    results = []
    for t, p, pr in zip(texts, preds, probs[:, 1]):
        results.append({
            "text": t,
            "pred": labels[int(p)],
            "spam_prob": float(pr)
        })
    return results

def main():
    parser = argparse.ArgumentParser(description="Detector de SPAM (sklearn o pytorch)")
    parser.add_argument("--engine", choices=["sklearn", "pytorch"], default="sklearn",
                        help="Motor de predicción a usar")
    parser.add_argument("texts", nargs="+", help="Texto(s) a clasificar entre comillas")
    args = parser.parse_args()

    if args.engine == "sklearn":
        results = predict_sklearn(args.texts)
    else:
        results = predict_pytorch(args.texts)

    for r in results:
        print("-"*60)
        print(f"Texto: {r['text']}")
        print(f"Predicción: {r['pred']} | Prob(Spam): {r['spam_prob']:.3f}")

if __name__ == "__main__":
    main()
