# Classificação de prestadores de serviços a partir de dados abertos de CNPJ

Projeto Integrador da Especialização em Ciência de Dados (UTFPR), por Ighor Jarenczuk Ubialli.

**Pergunta:** o código de atividade (CNAE) declarado à Receita Federal basta para saber que serviço uma empresa presta, ou o nome fantasia e os CNAEs secundários ajudam?

**Por quê:** este trabalho é a etapa de dados do **SaveMe**, uma ideia de app para chamar prestadores de serviços urgentes (mecânico, borracheiro, guincho, eletricista, encanador...) em cidades do interior do PR e de SC. Antes do app, é preciso saber quem são e onde estão os prestadores. O app não é implementado aqui.

## Resultado principal

| Modelo | Acerto (n = 35) | IC 95% |
|---|---|---|
| M0: só o CNAE principal | **83%** | 71–94% |
| M1: palavras do nome + CNAE principal + secundários | 71% | 57–86% |
| M2: TF-IDF + regressão logística (rótulos fracos de M1) | 71% | 57–86% |
| M1 sem secundários (análise feita depois dos erros) | 86% | 74–97% |

- Todos os erros do M1 vieram dos **CNAEs secundários**, que trazem um terço dos cadastros e inflam a oferta em 63% (25,0 mil contra 15,3 mil estabelecimentos nos 6 municípios).
- O M2 concordou com o M1 em 99,2% dos casos: treinado com rótulos fracos, ele reproduz a regra.
- 71% dos cadastros não têm nome fantasia, então o nome ajuda pouco.
- Quedas do Iguaçu tem menos de 10 estabelecimentos em 7 das 13 categorias.

**Limitações:** amostra de referência pequena (35), um único rotulador, e 29 dos 35 rótulos vieram de sites que reproduzem o cadastro, o que favorece o M0. Trate como estudo piloto.

![Oferta por 10 mil habitantes](saidas/figuras/fig3_oferta_cidades.png)

## Dados

| Fonte | O que foi usado |
|---|---|
| Receita Federal, dados abertos do CNPJ (versão 2026-11) | Estabelecimentos, Empresas, Simples Nacional |
| IBGE, estimativas de população 2026 (tabela 6579) | População dos 6 municípios |

- 74,4 milhões de estabelecimentos lidos; 7,0 milhões com algum CNAE de interesse; 3,4 milhões ativos; 503 mil ativos em PR e SC; 27,6 mil nos 6 municípios do estudo.
- **Privacidade:** endereço, telefone e e-mail nunca são extraídos. O repositório publica código, dicionários e resultados **agregados**; a base linha a linha e a amostra rotulada não são publicadas, porque nomes de MEI costumam ser nomes de pessoas. Testes automáticos barram CPF, e-mail e telefone em `saidas/`.

## Métodos

| Modelo | Como decide |
|---|---|
| M0 | Só o CNAE principal |
| M1 | Palavras-chave do nome + CNAE principal + CNAEs secundários |
| M2 | TF-IDF (palavras e n-gramas de caracteres + códigos CNAE) com regressão logística, treinado com os rótulos fracos de M1 |

Avaliação em uma amostra estratificada de 155 estabelecimentos conferidos manualmente em fonte externa (site, Google Maps, redes sociais), com F1 macro, matriz de confusão e intervalos de confiança por bootstrap.

## Estrutura

```
config.yaml        cidades, CNAEs, versão da base, sementes
dicionarios/       mapeamento CNAE→categoria, palavras-chave, abreviações
src/               extração, tratamento, modelos, avaliação
tests/             testes de regras e de privacidade das saídas
saidas/            só agregados: funil, métricas, oferta por cidade, figuras
```

## Como reproduzir

```bash
pip install -r requirements.txt
python -m pytest              # 20 testes: regras, casos conhecidos e privacidade das saídas
python -m src.executar baixar
python -m src.executar filtrar
python -m src.executar modelos
python -m src.executar avaliar   # requer data/rotulos_referencia.csv (rótulos manuais, não publicados)
```

O download completo da base da Receita tem cerca de 7 GB (Estabelecimentos, Empresas e Simples).

## Licença

Código sob licença MIT. Os dados são da Receita Federal e do IBGE, sob seus próprios termos.
