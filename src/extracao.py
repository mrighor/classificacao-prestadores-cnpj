"""Extração dos dados abertos do CNPJ (Receita Federal).

Lê os arquivos .zip publicados pela Receita e guarda só as colunas e linhas
necessárias. Endereço, telefone e e-mail nunca são lidos para a saída.

Fonte: https://arquivos.receitafederal.gov.br (pasta pública de dados abertos do CNPJ).
Os arquivos não têm cabeçalho, usam ';' como separador e codificação latin-1.
"""
from __future__ import annotations

import base64
import csv
import io
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load(open(RAIZ / "config.yaml", encoding="utf-8"))

# Posições no layout oficial do arquivo de Estabelecimentos
EST_COLS = {
    0: "cnpj_basico", 1: "cnpj_ordem", 2: "cnpj_dv", 3: "matriz_filial", 4: "nome_fantasia",
    5: "situacao", 6: "data_situacao", 7: "motivo_situacao", 10: "data_inicio",
    11: "cnae_principal", 12: "cnae_secundarias", 19: "uf", 20: "municipio_rf",
}
EMP_COLS = {0: "cnpj_basico", 1: "razao_social", 2: "natureza_juridica", 5: "porte"}
SIMPLES_COLS = {0: "cnpj_basico", 1: "opcao_simples", 4: "opcao_mei"}


def baixar(nome: str, destino: Path) -> Path:
    """Baixa um arquivo da pasta pública da Receita (WebDAV do Nextcloud)."""
    url = CONFIG["fonte"]["webdav"] + CONFIG["fonte"]["snapshot"] + "/" + nome
    token = base64.b64encode((CONFIG["fonte"]["token_publico"] + ":").encode()).decode()
    req = urllib.request.Request(url, headers={"Authorization": "Basic " + token, "User-Agent": "Mozilla/5.0"})
    destino.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=300) as r, open(destino, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    return destino


def _linhas(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as fh:
            yield from csv.reader(io.TextIOWrapper(fh, encoding="latin-1", newline=""), delimiter=";", quotechar='"')


def filtrar_estabelecimentos(zips: list[Path], saida: Path, cnaes: set[str]) -> dict:
    """Mantém estabelecimentos (qualquer situação) com CNAE principal ou secundário na lista.

    A situação é mantida para que o funil de filtros possa ser contado depois.
    """
    stats = {"lidas": 0, "mantidas": 0}
    with open(saida, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(EST_COLS.values())
        for zp in zips:
            for row in _linhas(zp):
                stats["lidas"] += 1
                if row[11] in cnaes or (row[12] and any(c in cnaes for c in row[12].split(","))):
                    w.writerow([row[i] for i in EST_COLS])
                    stats["mantidas"] += 1
    return stats


def filtrar_arquivo(args: tuple) -> tuple:
    """Versão para pool de processos: (zip, saída, cnaes) -> (saída, stats)."""
    zp, saida, cnaes = args
    return saida, filtrar_estabelecimentos([Path(zp)], Path(saida), set(cnaes))


def filtrar_basico_arquivo(args: tuple) -> tuple:
    zp, saida, basicos, colunas = args
    return saida, filtrar_por_basico([Path(zp)], Path(saida), basicos, colunas)


def filtrar_por_basico(zips: list[Path], saida: Path, basicos: set[str], colunas: dict[int, str]) -> int:
    n = 0
    with open(saida, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(colunas.values())
        for zp in zips:
            for row in _linhas(zp):
                if row[0] in basicos:
                    w.writerow([row[i] for i in colunas])
                    n += 1
    return n
