"""Limpeza e normalização dos dados de CNPJ.

Regras descritas em docs/requisitos.md. Nenhuma função aqui grava telefone,
e-mail ou endereço: esses campos nem são extraídos (ver src/extracao.py).
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIC = RAIZ / "dicionarios"

SITUACAO = {"01": "nula", "02": "ativa", "03": "suspensa", "04": "inapta", "08": "baixada"}

# Termos societários e de porte que não dizem nada sobre o serviço.
TERMOS_SOCIETARIOS = {
    "LTDA", "ME", "EPP", "EIRELI", "MEI", "SA", "S A", "EI", "SLU", "CIA", "E CIA",
    "LIMITADA", "MICROEMPRESA", "EMPRESARIO", "INDIVIDUAL",
}

_RE_ONZE_DIGITOS = re.compile(r"\d{11}")
_RE_NAO_ALFANUM = re.compile(r"[^A-Z0-9 ]+")
_RE_ESPACOS = re.compile(r"\s+")


def remover_cpf(texto: str) -> str:
    """Remove qualquer sequência de 11 dígitos (CPF do titular em razões sociais de MEI)."""
    return _RE_ONZE_DIGITOS.sub(" ", texto or "")


def sem_acento(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))


def carregar_abreviacoes() -> dict[str, str]:
    df = pd.read_csv(DIC / "abreviacoes.csv", dtype=str)
    return dict(zip(df.abreviacao, df.expansao))


ABREV = carregar_abreviacoes()


def normalizar(texto: str, abreviacoes: dict[str, str] = ABREV) -> str:
    """Caixa alta, sem acento, sem pontuação, sem termos societários, abreviações expandidas."""
    t = remover_cpf(texto)
    t = sem_acento(t.upper())
    t = t.replace("&", " E ").replace("/", " ").replace(".", " ").replace("-", " ")
    t = _RE_NAO_ALFANUM.sub(" ", t)
    t = re.sub(r"\b\d+\b", " ", t)  # números soltos (CNPJ, telefone, numeração) não ajudam
    palavras = [abreviacoes.get(p, p) for p in t.split()]
    palavras = [p for p in palavras if p not in TERMOS_SOCIETARIOS and len(p) > 1]
    return _RE_ESPACOS.sub(" ", " ".join(palavras)).strip()


def texto_base(nome_fantasia: str | None, razao_social: str | None) -> tuple[str, str]:
    """Nome fantasia quando existe; senão, razão social. Devolve (texto, origem)."""
    nf = (nome_fantasia or "").strip()
    if nf and nf not in {"0", "-", "."}:
        return nf, "nome_fantasia"
    return (razao_social or "").strip(), "razao_social"


def lista_secundarias(valor: str | float | None) -> list[str]:
    if not isinstance(valor, str) or not valor.strip():
        return []
    return [c.strip().zfill(7) for c in valor.split(",") if c.strip()]


def cnpj_completo(basico: str, ordem: str, dv: str) -> str:
    return f"{str(basico).zfill(8)}{str(ordem).zfill(4)}{str(dv).zfill(2)}"
