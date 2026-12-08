"""Avaliação dos modelos na amostra de referência rotulada manualmente."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROTULOS_PT = {
    "mecânica": "mecanica", "funilaria e pintura": "funilaria_pintura", "auto elétrica": "auto_eletrica",
    "alinhamento e balanceamento": "alinhamento_balanceamento", "borracharia": "borracharia", "guincho": "guincho",
    "eletricista": "eletricista", "encanador": "encanador", "ar-condicionado": "ar_condicionado",
    "pedreiro": "pedreiro", "pintor": "pintor", "marido de aluguel": "marido_aluguel", "chaveiro": "chaveiro",
    "outro": "outro", "indefinido": "indefinido",
}


def metricas(y: pd.Series, p: pd.Series, rotulos: list[str]) -> dict:
    return {
        "acuracia": accuracy_score(y, p),
        "f1_macro": f1_score(y, p, labels=rotulos, average="macro", zero_division=0),
    }


def por_categoria(y, p, rotulos) -> pd.DataFrame:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=rotulos, zero_division=0)
    return pd.DataFrame({"categoria": rotulos, "precisao": pr, "recall": rc, "f1": f1, "suporte": sup})


def bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], rotulos: list[str], n: int = 1000, semente: int = 42):
    """IC 95% por reamostragem dos casos. Devolve também a diferença pareada entre modelos."""
    rng = np.random.default_rng(semente)
    idx = np.arange(len(y))
    amostras = {k: {"acuracia": [], "f1_macro": []} for k in preds}
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        for k, p in preds.items():
            m = metricas(y[b], p[b], rotulos)
            amostras[k]["acuracia"].append(m["acuracia"])
            amostras[k]["f1_macro"].append(m["f1_macro"])
    linhas = []
    for k, d in amostras.items():
        for met, vals in d.items():
            ponto = metricas(y, preds[k], rotulos)[met]
            linhas.append({"modelo": k, "metrica": met, "valor": ponto,
                           "ic_inf": np.percentile(vals, 2.5), "ic_sup": np.percentile(vals, 97.5)})
    return pd.DataFrame(linhas), amostras


def acuracia_ponderada(y, p, pesos) -> float:
    """Acurácia estimada na população, ponderando cada caso pelo tamanho do seu estrato."""
    w = np.asarray(pesos, dtype=float)
    return float(np.sum(w * (np.asarray(y) == np.asarray(p))) / np.sum(w))


def matriz(y, p, rotulos) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y, p, labels=rotulos), index=rotulos, columns=rotulos)
