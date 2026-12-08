"""Montagem da base tratada, funil de filtros e amostra para rotulagem."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.modelos import CATEGORIAS, m0, m1
from src.tratamento import SITUACAO, cnpj_completo, lista_secundarias, normalizar, texto_base

RAIZ = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load(open(RAIZ / "config.yaml", encoding="utf-8"))
CID_RF = {v[0]: (k, v[1], v[2]) for k, v in CONFIG["cidades"].items()}  # cod_receita -> (ibge, nome, uf)


def montar_base(est_csv: Path, emp_csv: Path, simples_csv: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Junta estabelecimentos, empresas e Simples; aplica filtros; devolve base e funil."""
    est = pd.read_csv(est_csv, dtype=str, keep_default_na=False)
    emp = pd.read_csv(emp_csv, dtype=str, keep_default_na=False).drop_duplicates("cnpj_basico")
    sim = pd.read_csv(simples_csv, dtype=str, keep_default_na=False).drop_duplicates("cnpj_basico")
    funil = [{"etapa": "Estabelecimentos com CNAE de interesse (Brasil, qualquer situação)", "registros": len(est)}]

    est["cnpj"] = [cnpj_completo(b, o, d) for b, o, d in zip(est.cnpj_basico, est.cnpj_ordem, est.cnpj_dv)]
    est = est.drop_duplicates("cnpj")
    funil.append({"etapa": "CNPJ único", "registros": len(est)})

    est["situacao_desc"] = est.situacao.str.zfill(2).map(SITUACAO).fillna("outra")
    ativos = est[est.situacao.str.zfill(2) == CONFIG["situacao_ativa"]].copy()
    funil.append({"etapa": "Situação cadastral ativa", "registros": len(ativos)})

    ativos = ativos[ativos.uf.isin(CONFIG["ufs_treino"])].copy()
    funil.append({"etapa": "Paraná e Santa Catarina", "registros": len(ativos)})

    ativos = ativos.merge(emp, on="cnpj_basico", how="left").merge(sim, on="cnpj_basico", how="left")
    ativos["mei"] = ativos.opcao_mei.eq("S")
    ativos["secundarias"] = ativos.cnae_secundarias.map(lista_secundarias)
    tb = [texto_base(nf, rs) for nf, rs in zip(ativos.nome_fantasia, ativos.razao_social)]
    ativos["texto_bruto"] = [t for t, _ in tb]
    ativos["origem_texto"] = [o for _, o in tb]
    ativos["texto"] = ativos.texto_bruto.map(normalizar)
    ativos["ano_inicio"] = pd.to_numeric(ativos.data_inicio.str[:4], errors="coerce")

    cid = ativos.municipio_rf.map(lambda c: CID_RF.get(c, (None, None, None)))
    ativos["cod_ibge"] = [c[0] for c in cid]
    ativos["municipio"] = [c[1] for c in cid]
    ok = ativos.uf.values == np.array([c[2] for c in cid], dtype=object)
    ativos.loc[~ok, ["cod_ibge", "municipio"]] = None
    funil.append({"etapa": "Nos 6 municípios do estudo", "registros": int(ativos.municipio.notna().sum())})

    ativos["m0"] = ativos.cnae_principal.map(m0)
    r1 = [m1(t, c, s) for t, c, s in zip(ativos.texto, ativos.cnae_principal, ativos.secundarias)]
    ativos["m1"] = [c for c, _ in r1]
    ativos["m1_motivo"] = [m for _, m in r1]
    return ativos, funil


def contexto_situacao(est_csv: Path) -> pd.DataFrame:
    """Contagem por situação cadastral e categoria do CNAE principal no Brasil (contexto)."""
    est = pd.read_csv(est_csv, dtype=str, keep_default_na=False, usecols=["situacao", "cnae_principal"])
    est["situacao"] = est.situacao.str.zfill(2).map(SITUACAO).fillna("outra")
    est["categoria_m0"] = est.cnae_principal.map(m0)
    return est.groupby(["categoria_m0", "situacao"]).size().unstack(fill_value=0)


def amostra_rotulagem(base: pd.DataFrame, n: int, semente: int) -> pd.DataFrame:
    """Amostra aleatória estratificada pela categoria sugerida (M1) nos 6 municípios.

    Cada estrato recebe o mesmo número de casos (alocação igual), para que categorias raras
    tenham casos suficientes. O peso de cada caso (tamanho do estrato / casos sorteados) é
    guardado para estimar a acurácia na população inteira.
    """
    cid = base[base.municipio.notna()].copy()
    tamanhos = cid.m1.value_counts()
    por_cat = max(1, -(-n // len(CATEGORIAS)))  # arredonda para cima
    partes = []
    for i, c in enumerate(CATEGORIAS):
        g = cid[cid.m1 == c]
        if g.empty:
            continue
        k = min(len(g), por_cat)
        s = g.sample(k, random_state=semente + i)
        s["peso_amostral"] = tamanhos[c] / k
        partes.append(s)
    amostra = pd.concat(partes)
    return amostra.sample(frac=1, random_state=semente)
