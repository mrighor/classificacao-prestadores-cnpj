"""Modelos de classificação do tipo de serviço.

M0: regra pelo CNAE principal (só códigos com categoria direta).
M1: regra com palavras-chave do nome, CNAE principal e CNAEs secundários.
M2: TF-IDF (palavras + n-gramas de caracteres + tokens de CNAE) com modelo linear,
    treinado com os rótulos fracos de M1.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIC = RAIZ / "dicionarios"

CATEGORIAS = [
    "mecanica", "funilaria_pintura", "auto_eletrica", "alinhamento_balanceamento", "borracharia", "guincho",
    "eletricista", "encanador", "ar_condicionado", "pedreiro", "pintor", "chaveiro", "marido_aluguel", "outro",
]
AUTOMOTIVAS = {"mecanica", "funilaria_pintura", "auto_eletrica", "alinhamento_balanceamento", "borracharia", "guincho"}


def carregar_mapa() -> pd.DataFrame:
    return pd.read_csv(DIC / "cnae_categoria.csv", dtype=str)


def carregar_palavras() -> pd.DataFrame:
    df = pd.read_csv(DIC / "palavras_chave.csv", dtype={"categoria": str, "termo": str, "prioridade": int})
    df["regex"] = df.termo.map(lambda t: re.compile(r"\b" + re.escape(t) + r"\b"))
    return df


MAPA = carregar_mapa()
DIRETO = dict(MAPA.loc[MAPA.tipo == "direto", ["cnae", "categoria"]].values)
PALAVRAS = carregar_palavras()


# ---------------------------------------------------------------- M0
def m0(cnae_principal: str) -> str:
    return DIRETO.get(str(cnae_principal).zfill(7), "outro")


# ---------------------------------------------------------------- M1
_TERMO = {t: (c, int(p)) for c, t, p in PALAVRAS[["categoria", "termo", "prioridade"]].itertuples(index=False)}
# Uma só expressão, termos mais longos primeiro: "AUTO ELETRICA" consome "ELETRICA".
_RX_TERMOS = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(_TERMO, key=len, reverse=True)) + r")\b")


def casar_palavras(texto: str) -> list[tuple[str, int, str]]:
    """Lista de (categoria, prioridade, termo) encontrados no texto normalizado."""
    return [(*_TERMO[t], t) for t in _RX_TERMOS.findall(texto)]


def m1(texto: str, cnae_principal: str, secundarias: list[str]) -> tuple[str, str]:
    """Devolve (categoria, motivo)."""
    cat_principal = DIRETO.get(str(cnae_principal).zfill(7))
    cats_cnae = [c for c in [cat_principal] + [DIRETO.get(s) for s in secundarias] if c]
    achados = casar_palavras(texto)
    if achados:
        melhor = min(p for _, p, _ in achados)
        empate = [c for c, p, _ in achados if p == melhor]
        # Termo genérico de pintura num estabelecimento automotivo é funilaria.
        if "pintor" in empate and cat_principal in AUTOMOTIVAS:
            empate = ["funilaria_pintura" if c == "pintor" else c for c in empate]
        if melhor >= 2 and cat_principal and cat_principal not in empate:
            # Termo fraco (OFICINA, PINTURA, HIDRAULICA...) não derruba um CNAE principal específico,
            # a menos que seja coerente com algum CNAE do estabelecimento.
            coerentes = [c for c in empate if c in cats_cnae]
            if coerentes:
                return coerentes[0], f"palavra ({melhor}) + cnae"
            return cat_principal, "cnae principal (palavra fraca divergente)"
        for c in empate:
            if c in cats_cnae:
                return c, f"palavra ({melhor}) + cnae"
        return empate[0], f"palavra ({melhor})"
    if cat_principal:
        return cat_principal, "cnae principal"
    for s in secundarias:
        if s in DIRETO:
            return DIRETO[s], "cnae secundario"
    return "outro", "sem evidencia"


# ---------------------------------------------------------------- M2
def texto_m2(texto: str, cnae_principal: str, secundarias: list[str]) -> str:
    tokens = [f"CP_{str(cnae_principal).zfill(7)}"] + [f"CS_{s}" for s in secundarias]
    return f"{texto} {' '.join(tokens)}"


def construir_m2(C: float = 4.0, modelo: str = "logreg"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    feats = FeatureUnion([
        ("palavras", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    if modelo == "svm":
        clf = LinearSVC(C=C, class_weight="balanced")
    else:
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return Pipeline([("feats", feats), ("clf", clf)])
