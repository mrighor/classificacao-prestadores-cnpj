"""Testes de privacidade e consistência sobre tudo o que vai para saidas/ (publicado no repositório)."""
import re
from pathlib import Path

import pandas as pd
import pytest

SAIDAS = Path(__file__).resolve().parents[1] / "saidas"
ARQUIVOS = sorted(p for p in SAIDAS.rglob("*") if p.suffix in {".csv", ".json", ".md", ".txt"})

RE_CPF = re.compile(r"\d{11}")
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
RE_TELEFONE = re.compile(r"\(?\d{2}\)?\s?9?\d{4}-?\d{4}")
COLUNAS_PROIBIDAS = {"nome_fantasia", "razao_social", "texto", "cnpj", "cnpj_basico", "logradouro", "telefone", "email"}


@pytest.mark.parametrize("arq", ARQUIVOS, ids=lambda p: p.name)
def test_sem_dado_pessoal(arq):
    txt = arq.read_text(encoding="utf-8")
    assert not RE_CPF.search(txt), "sequência de 11 dígitos"
    assert not RE_EMAIL.search(txt), "e-mail"
    assert not RE_TELEFONE.search(txt), "telefone"


@pytest.mark.parametrize("arq", [p for p in ARQUIVOS if p.suffix == ".csv"], ids=lambda p: p.name)
def test_sem_colunas_identificadoras(arq):
    cols = set(pd.read_csv(arq, nrows=0).columns)
    assert not cols & COLUNAS_PROIBIDAS


def test_funil_fecha():
    f = pd.read_csv(SAIDAS / "funil.csv")
    # cada etapa tem no máximo tantos registros quanto a anterior
    assert (f["registros"].diff().fillna(0) <= 0).all()


def test_toda_cidade_tem_contagem():
    o = pd.read_csv(SAIDAS / "oferta_por_cidade.csv")
    assert o["municipio"].nunique() == 6
