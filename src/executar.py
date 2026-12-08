"""Executa o pipeline de ponta a ponta.

    python -m src.executar baixar      # ~7 GB da Receita (Estabelecimentos, Empresas, Simples) + tabelas auxiliares
    python -m src.executar filtrar     # filtra pelos CNAEs de interesse e monta a base de PR e SC
    python -m src.executar modelos     # aplica M0, M1 e treina M2; sorteia a amostra para rotulagem
    python -m src.executar avaliar     # avalia na amostra rotulada (data/rotulos_referencia.csv) e gera saidas/

Os dados ficam em data/ (fora do Git). Só agregados vão para saidas/.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import extracao
from src.avaliacao import ROTULOS_PT, bootstrap
from src.modelos import CATEGORIAS, construir_m2, m1, texto_m2
from src.pipeline import CONFIG, amostra_rotulagem, montar_base

RAIZ = Path(__file__).resolve().parents[1]
RAW, INTER, SAIDAS = RAIZ / "data" / "raw", RAIZ / "data" / "interim", RAIZ / "saidas"
CNAES = sorted(pd.read_csv(RAIZ / "dicionarios" / "cnae_categoria.csv", dtype=str).cnae)
ARQS = [f"Estabelecimentos{i}.zip" for i in range(10)] + [f"Empresas{i}.zip" for i in range(10)] + ["Simples.zip"]


def baixar():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda n: extracao.baixar(n, RAW / n), ARQS))


def filtrar():
    INTER.mkdir(parents=True, exist_ok=True)
    jobs = [(str(RAW / f"Estabelecimentos{i}.zip"), str(INTER / f"est_{i}.csv"), CNAES) for i in range(10)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        stats = [s for _, s in ex.map(extracao.filtrar_arquivo, jobs)]
    est = pd.concat([pd.read_csv(j[1], dtype=str, keep_default_na=False) for j in jobs], ignore_index=True)
    est.to_csv(INTER / "estabelecimentos_filtrados.csv", index=False)
    json.dump({"lidas": sum(s["lidas"] for s in stats), "mantidas": len(est)}, open(INTER / "stats.json", "w"))
    bas = set(est.loc[(est.situacao == "02") & est.uf.isin(CONFIG["ufs_treino"]), "cnpj_basico"])
    jobs = [(str(RAW / f"Empresas{i}.zip"), str(INTER / f"emp_{i}.csv"), bas, extracao.EMP_COLS) for i in range(10)]
    jobs.append((str(RAW / "Simples.zip"), str(INTER / "simples_filtrado.csv"), bas, extracao.SIMPLES_COLS))
    with ProcessPoolExecutor(max_workers=11) as ex:
        list(ex.map(extracao.filtrar_basico_arquivo, jobs))
    pd.concat([pd.read_csv(INTER / f"emp_{i}.csv", dtype=str) for i in range(10)]).to_csv(INTER / "empresas_filtradas.csv", index=False)


def modelos():
    base, funil = montar_base(INTER / "estabelecimentos_filtrados.csv", INTER / "empresas_filtradas.csv", INTER / "simples_filtrado.csv")
    stats = json.load(open(INTER / "stats.json"))
    funil = [{"etapa": "Estabelecimentos no CNPJ (Brasil, todas as situações)", "registros": stats["lidas"]}] + funil
    SAIDAS.mkdir(exist_ok=True)
    pd.DataFrame(funil).to_csv(SAIDAS / "funil.csv", index=False)
    amostra = amostra_rotulagem(base, CONFIG["amostra"]["tamanho"], CONFIG["amostra"]["semente"])
    treino = base[~base.cnpj.isin(amostra.cnpj)]
    sub = pd.concat([g.sample(min(len(g), 20000), random_state=42) for _, g in treino.groupby("m1")])
    m2 = construir_m2(C=4.0).fit([texto_m2(t, c, s) for t, c, s in zip(sub.texto, sub.cnae_principal, sub.secundarias)], sub.m1)
    cid = base[base.municipio.notna()].copy()
    cid["m2"] = m2.predict([texto_m2(t, c, s) for t, c, s in zip(cid.texto, cid.cnae_principal, cid.secundarias)])
    cid["m1b"] = [m1(t, c, [])[0] for t, c in zip(cid.texto, cid.cnae_principal)]
    cid.to_pickle(INTER / "base_6_cidades.pkl")
    amostra.to_pickle(INTER / "amostra.pkl")


def avaliar():
    cid = pd.read_pickle(INTER / "base_6_cidades.pkl")
    am = pd.read_pickle(INTER / "amostra.pkl").merge(cid[["cnpj", "m2", "m1b"]], on="cnpj")
    rot = pd.read_csv(RAIZ / "data" / "rotulos_referencia.csv", dtype=str)  # colunas: cnpj, categoria_correta
    rot["gold"] = rot.categoria_correta.map(ROTULOS_PT)
    am = am.merge(rot[["cnpj", "gold"]], on="cnpj").query("gold != 'indefinido'")
    preds = {"M0": am.m0.values, "M1": am.m1.values, "M2": am.m2.values, "M1 sem secundários": am.m1b.values}
    tab, _ = bootstrap(am.gold.values, preds, sorted(set(am.gold)), n=2000)
    tab.to_csv(SAIDAS / "metricas_modelos.csv", index=False, float_format="%.4f")
    pop = pd.read_csv(INTER / "populacao_ibge.csv").set_index("municipio").pop_2026
    linhas = []
    for mod in ["m0", "m1", "m1b"]:
        ct = pd.crosstab(cid.municipio, cid[mod]).reindex(columns=[c for c in CATEGORIAS if c != "outro"], fill_value=0)
        for mun, r in ct.iterrows():
            for cat, n in r.items():
                linhas.append({"modelo": mod.upper(), "municipio": mun, "categoria": cat, "prestadores": int(n),
                               "por_10mil_hab": round(n / pop[mun] * 1e4, 2)})
    pd.DataFrame(linhas).to_csv(SAIDAS / "oferta_por_cidade.csv", index=False)


if __name__ == "__main__":
    {"baixar": baixar, "filtrar": filtrar, "modelos": modelos, "avaliar": avaliar}[sys.argv[1]]()
