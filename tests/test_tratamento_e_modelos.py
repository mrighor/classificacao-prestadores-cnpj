import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.modelos import m0, m1  # noqa: E402
from src.tratamento import cnpj_completo, lista_secundarias, normalizar, remover_cpf, texto_base  # noqa: E402


def test_remove_cpf_de_razao_social_de_mei():
    assert "12345678901" not in remover_cpf("JOAO DA SILVA 12345678901")


def test_normalizar_remove_acento_societario_e_expande_abreviacao():
    assert normalizar("Auto Mec. São João LTDA - ME") == "AUTO MECANICA SAO JOAO"


def test_normalizar_remove_numeros_soltos_e_mantem_24h():
    assert normalizar("MARIA 98765432100 ELETRICISTA 24H 1234") == "MARIA ELETRICISTA 24H"


def test_texto_base_usa_razao_social_quando_nome_fantasia_vazio():
    assert texto_base("", "JOSE ENCANADOR") == ("JOSE ENCANADOR", "razao_social")
    assert texto_base("HIDRO JOSE", "JOSE SOUZA") == ("HIDRO JOSE", "nome_fantasia")


def test_secundarias_viram_lista_de_7_digitos():
    assert lista_secundarias("4520001,4520006") == ["4520001", "4520006"]
    assert lista_secundarias("") == []


def test_cnpj_completo_tem_14_digitos():
    assert len(cnpj_completo("123", "1", "9")) == 14


def test_m0_usa_so_cnae_principal():
    assert m0("4520006") == "borracharia"
    assert m0("4399199") == "outro"  # código genérico não tem categoria direta


def test_casos_conhecidos_m1():
    assert m1("MARIDO DE ALUGUEL SILVA", "4399199", [])[0] == "marido_aluguel"
    assert m1("AUTO SOCORRO BOA VIAGEM", "4520001", [])[0] == "guincho"
    assert m1("PINTURAS SANTOS", "4520002", [])[0] == "funilaria_pintura"
    assert m1("AUTO ELETRICA CENTRAL", "4520001", [])[0] == "auto_eletrica"
    assert m1("OFICINA DO ZE", "4520006", [])[0] == "borracharia"  # palavra fraca não derruba CNAE específico
    assert m1("COMERCIO DE PECAS", "4530703", ["4520001"])[0] == "mecanica"
    assert m1("JOAO DA SILVA", "4711302", [])[0] == "outro"
