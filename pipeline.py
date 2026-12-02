"""
pipeline.py · Frente 3: pipeline de pré-processamento e reprodutibilidade
Briefing 1 (Diretoria de Logística) · Dataset Olist

Este arquivo é a VERSÃO OFICIAL do pipeline. O notebook, os testes e o painel
importam daqui, então existe uma única fonte de verdade para o tratamento.

Uso no notebook / Colab:
    from pipeline import carregar_brutos, preprocessar, ver_registro
    brutos = carregar_brutos("data")          # pasta com os CSVs originais
    tabela = preprocessar(**brutos)
    display(ver_registro(tabela))             # o que cada etapa alterou

Uso no terminal (apresentação ao vivo):
    python pipeline.py --dados pasta_da_amostra --saida tabela_amostra.csv
    (com --transformacoes grava também as tabelas codificada, minmax e zscore)

Transformações da Frente 2 (one-hot, MinMax, Z-score) e filtros de seleção:
    tabela, transf = preprocessar(**brutos, com_transformacoes=True)
    diagnostico_selecao(tabela)

Regras seguidas (enunciado, seção 4, item 9):
  * recebe os DataFrames BRUTOS, lidos direto dos arquivos originais;
  * devolve a tabela analítica final (uma linha por item de pedido);
  * funciona em qualquer recorte com a mesma estrutura, sem ajuste manual;
  * nenhuma etapa depende de aleatoriedade, da ordem das linhas nem do
    tamanho da amostra -> mesma entrada, mesma saída;
  * codificação e escalas usam categorias e parâmetros fixos, então as
    colunas e os valores transformados também não mudam com a amostra.

# [IA] registro 6 - consolidação do preprocessar() em módulo, validação de entrada,
#      limites de outlier fixos e testes de reprodutibilidade (ver uso_de_ia.md)
"""

import argparse
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Constantes
# ---------------------------------------------------------------------------

# nomes padrão dos arquivos da Olist (só os usados no briefing 1)
ARQUIVOS = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
}

# colunas mínimas que cada tabela bruta precisa ter
COLUNAS_OBRIGATORIAS = {
    "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp",
               "order_approved_at", "order_delivered_carrier_date",
               "order_delivered_customer_date", "order_estimated_delivery_date"],
    "items": ["order_id", "order_item_id", "product_id", "seller_id",
              "shipping_limit_date", "price", "freight_value"],
    "products": ["product_id", "product_category_name", "product_weight_g",
                 "product_length_cm", "product_height_cm", "product_width_cm"],
    "customers": ["customer_id", "customer_unique_id", "customer_city", "customer_state"],
    "sellers": ["seller_id", "seller_city", "seller_state"],
}

# chave de cada tabela (usada para remover duplicatas)
CHAVES = {
    "orders": ["order_id"],
    "items": ["order_id", "order_item_id"],
    "products": ["product_id"],
    "customers": ["customer_id"],
    "sellers": ["seller_id"],
}

COLUNAS_DATAS_ORDERS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

COLUNAS_NUMERICAS = {
    "items": ["order_item_id", "price", "freight_value"],
    "products": ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"],
}

# Limites de outlier (Q3 + 1,5·IQR) calculados UMA VEZ sobre a base completa
# (itens com prazo_valido = 1). Usar limites fixos é uma decisão de
# reprodutibilidade: numa amostra pequena o IQR muda, e a mesma entrega
# poderia ser "outlier" num recorte e "normal" em outro.
# Para recalcular sobre os dados recebidos: preprocessar(..., limites_outlier="recalcular")
LIMITES_OUTLIER_REFERENCIA = {
    "approved_ate_carrier_dias": 7.8135,
    "carrier_ate_deliver_dias": 23.7646,
    "purchase_ate_deliver_dias": 28.9987,
}

# ordem fixa das colunas da tabela analítica
COLUNAS_FINAIS = [
    "order_id", "order_item_id", "order_status",
    "customer_id", "customer_unique_id", "customer_city", "customer_state",
    "seller_id", "seller_city", "seller_state",
    "product_id", "product_category_name",
    "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
    "price", "freight_value",
    "order_purchase_timestamp", "order_approved_at", "shipping_limit_date",
    "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date",
    "compra_ate_approved_dias", "approved_ate_carrier_dias", "carrier_ate_deliver_dias",
    "purchase_ate_deliver_dias", "diferenca_previsao_dias",
    "entrega_atrasada", "postagem_atrasada_vendedor", "prazo_valido",
    "outlier_approved_ate_carrier", "outlier_carrier_ate_deliver", "outlier_purchase_ate_deliver",
    "flag_entregue_sem_data", "flag_aprovacao_apos_envio", "flag_envio_apos_entrega",
    "flag_envio_antes_compra",
    # features da Frente 2 (agora dentro do pipeline)
    "purchase_month", "purchase_weekday", "same_state", "delivery_delay_category",
]


# ---------------------------------------------------------------------------
# 2. Leitura dos arquivos brutos
# ---------------------------------------------------------------------------

def encontrar_pasta_dados(candidatas=(".", "..", "data", "dados", "/content/data", "/content")):
    """Procura a pasta que tem os CSVs da Olist (repositório, pasta de cima ou Colab)."""
    for pasta in candidatas:
        if os.path.exists(os.path.join(pasta, ARQUIVOS["orders"])):
            return pasta
    raise FileNotFoundError(f"Nenhuma das pastas {list(candidatas)} tem {ARQUIVOS['orders']}")


def carregar_brutos(pasta=None):
    """Lê os 5 CSVs originais de uma pasta e devolve um dicionário de DataFrames.

    Sem pasta, usa encontrar_pasta_dados() (procura em ".", "..", "data" e no Colab).

    Os IDs são lidos como texto para não perderem zeros nem virarem número.
    Nenhum tratamento é feito aqui: o preprocessar() recebe os dados crus.
    """
    if pasta is None:
        pasta = encontrar_pasta_dados()
    faltando = [arq for arq in ARQUIVOS.values() if not os.path.exists(os.path.join(pasta, arq))]
    if faltando:
        raise FileNotFoundError(f"Arquivos não encontrados em '{pasta}': {faltando}")

    ids = {"order_id": str, "customer_id": str, "customer_unique_id": str,
           "product_id": str, "seller_id": str}
    brutos = {}
    for nome, arquivo in ARQUIVOS.items():
        brutos[nome] = pd.read_csv(os.path.join(pasta, arquivo), dtype=ids)
    return brutos


# ---------------------------------------------------------------------------
# 3. Funções auxiliares
# ---------------------------------------------------------------------------

def padronizar_nomes(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def validar_entrada(tabelas):
    """Confere se cada tabela tem as colunas obrigatórias.

    Se faltar alguma coluna, o erro diz exatamente qual. É melhor parar aqui
    do que gerar uma tabela errada sem perceber.
    """
    problemas = []
    for nome, colunas in COLUNAS_OBRIGATORIAS.items():
        faltando = [c for c in colunas if c not in tabelas[nome].columns]
        if faltando:
            problemas.append(f"{nome}: faltam as colunas {faltando}")
    if problemas:
        raise ValueError("Estrutura dos arquivos diferente da Olist -> " + "; ".join(problemas))


def limpar_cidade(serie):
    # cidade de vendedor com número, barra, vírgula, @ ou \ (ou vazia) vira nao_informada
    suja = serie.astype("string").str.contains(r"[0-9/,@\\]", regex=True, na=False)
    return serie.mask(suja | serie.isnull(), "nao_informada")


def dias_entre(fim, inicio):
    return (fim - inicio).dt.total_seconds() / 86400


# ---------------------------------------------------------------------------
# 4. Etapas do pipeline (cada uma anota no registro o que alterou)
# ---------------------------------------------------------------------------

def _padronizar_textos(tabelas, registro):
    # tira espaços nas pontas de todas as colunas de texto e põe a UF em maiúsculas.
    # Na base completa não muda nada, mas protege contra uma amostra "suja".
    for nome, df in tabelas.items():
        alterados = 0
        for coluna in df.select_dtypes(include=["object", "string"]).columns:
            original = df[coluna]
            novo = original.astype("string").str.strip()
            if coluna.endswith("_state"):
                novo = novo.str.upper()
            # string vazia depois do strip conta como ausente
            novo = novo.mask(novo == "")
            mudou = (original.astype("string") != novo).fillna(False) & original.notna()
            alterados += int(mudou.sum())
            df[coluna] = novo.astype(object).where(novo.notna(), np.nan)
        registro.append((f"{nome}: textos padronizados (espaços/UF)", alterados))
    return tabelas


def _converter_numericos(tabelas, registro):
    # garante tipo numérico; valor que não for número vira NaN (e é contado)
    for nome, colunas in COLUNAS_NUMERICAS.items():
        for coluna in colunas:
            antes = tabelas[nome][coluna].isnull().sum()
            tabelas[nome][coluna] = pd.to_numeric(tabelas[nome][coluna], errors="coerce")
            virou_nan = int(tabelas[nome][coluna].isnull().sum() - antes)
            if virou_nan:
                registro.append((f"{nome}: {coluna} não numérico -> NaN", virou_nan))
    return tabelas


def _remover_duplicatas(tabelas, registro):
    for nome, chave in CHAVES.items():
        n = len(tabelas[nome])
        tabelas[nome] = tabelas[nome].drop_duplicates().drop_duplicates(subset=chave)
        registro.append((f"{nome}: duplicatas removidas", n - len(tabelas[nome])))
    return tabelas


def converter_data(serie):
    """Converte texto em datetime sem depender de "adivinhação" do pandas.

    1º tenta o formato dos arquivos da Olist (2017-10-02 10:56:33);
    2º o que não bater (ex.: arquivo salvo pelo Excel como 02/10/2017 10:56)
       é lido no formato brasileiro, dia primeiro;
    o que ainda assim não for data vira NaT (e é contado no registro).
    Resultado: o mesmo texto vira sempre a mesma data, em qualquer amostra.
    """
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie
    texto = serie.astype("string")
    datas = pd.to_datetime(texto, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    resto = datas.isnull() & texto.notna()
    if resto.any():
        datas.loc[resto] = pd.to_datetime(texto[resto], format="mixed", dayfirst=True, errors="coerce")
    return datas


def _tratar_datas(orders, items, registro):
    for coluna in COLUNAS_DATAS_ORDERS:
        antes = orders[coluna].isnull().sum()
        orders[coluna] = converter_data(orders[coluna])
        registro.append((f"orders: {coluna} virou NaT", int(orders[coluna].isnull().sum() - antes)))

    antes = items["shipping_limit_date"].isnull().sum()
    items["shipping_limit_date"] = converter_data(items["shipping_limit_date"])
    registro.append(("items: shipping_limit_date virou NaT",
                     int(items["shipping_limit_date"].isnull().sum() - antes)))
    return orders, items


def _limpar_dimensoes(products, customers, sellers, registro):
    # products: categoria ausente e peso zero (as outras medidas ausentes ficam como estão)
    products = products[COLUNAS_OBRIGATORIAS["products"]].copy()
    n = products["product_category_name"].isnull().sum()
    products["product_category_name"] = products["product_category_name"].fillna("nao_informado")
    registro.append(("products: categoria ausente -> nao_informado", int(n)))
    peso_zerado = products["product_weight_g"] == 0
    products.loc[peso_zerado, "product_weight_g"] = np.nan
    registro.append(("products: peso zero -> NaN", int(peso_zerado.sum())))

    # customers e sellers: só as colunas usadas e cidade suja (só nos vendedores)
    customers = customers[COLUNAS_OBRIGATORIAS["customers"]].copy()
    sellers = sellers[COLUNAS_OBRIGATORIAS["sellers"]].copy()
    sellers["seller_city"] = limpar_cidade(sellers["seller_city"])
    registro.append(("sellers: cidade -> nao_informada",
                     int((sellers["seller_city"] == "nao_informada").sum())))
    return products, customers, sellers


def _montar_tabela_analitica(items, orders, customers, sellers, products, registro):
    # item sem pedido correspondente não tem status nem datas: não dá para medir prazo.
    # Isso não acontece na base completa, mas acontece se cada arquivo da amostra
    # for recortado separadamente.
    orfao = ~items["order_id"].isin(orders["order_id"])
    registro.append(("items sem pedido correspondente (removidos)", int(orfao.sum())))
    items = items[~orfao]

    registro.append(("pedidos que não aparecem em nenhum item (ficam fora da tabela)",
                     int((~orders["order_id"].isin(items["order_id"])).sum())))

    # merges (uma linha por item do pedido)
    df = items.merge(orders, on="order_id", how="left", validate="many_to_one")
    df = df.merge(customers, on="customer_id", how="left", validate="many_to_one")
    df = df.merge(sellers, on="seller_id", how="left", validate="many_to_one")
    df = df.merge(products, on="product_id", how="left", validate="many_to_one")
    assert len(df) == len(items), "o merge mudou a quantidade de itens"

    # item cujo cliente, vendedor ou produto não veio na amostra é mantido
    # (as datas existem), só fica sem UF/categoria
    sem_dimensao = (~df["customer_id"].isin(customers["customer_id"])
                    | ~df["seller_id"].isin(sellers["seller_id"])
                    | ~df["product_id"].isin(products["product_id"]))
    registro.append(("itens sem cliente/vendedor/produto correspondente (mantidos)",
                     int(sem_dimensao.sum())))
    df["product_category_name"] = df["product_category_name"].fillna("nao_informado")
    return df


def _flagar_datas_fora_de_ordem(df):
    # flags: datas faltando ou fora de ordem (as datas originais não mudam)
    entregue = df["order_status"] == "delivered"
    sem_data = (df["order_approved_at"].isnull() | df["order_delivered_carrier_date"].isnull()
                | df["order_delivered_customer_date"].isnull())
    df["flag_entregue_sem_data"] = (entregue & sem_data).astype("int8")
    df["flag_aprovacao_apos_envio"] = (df["order_approved_at"] > df["order_delivered_carrier_date"]).astype("int8")
    df["flag_envio_apos_entrega"] = (df["order_delivered_carrier_date"] > df["order_delivered_customer_date"]).astype("int8")
    df["flag_envio_antes_compra"] = (df["order_delivered_carrier_date"] < df["order_purchase_timestamp"]).astype("int8")
    return df, entregue


def _calcular_prazos(df, entregue, negativos_como_nulo, registro):
    # prazos em dias
    df["compra_ate_approved_dias"] = dias_entre(df["order_approved_at"], df["order_purchase_timestamp"])
    df["approved_ate_carrier_dias"] = dias_entre(df["order_delivered_carrier_date"], df["order_approved_at"])
    df["carrier_ate_deliver_dias"] = dias_entre(df["order_delivered_customer_date"], df["order_delivered_carrier_date"])
    df["purchase_ate_deliver_dias"] = dias_entre(df["order_delivered_customer_date"], df["order_purchase_timestamp"])
    df["diferenca_previsao_dias"] = dias_entre(df["order_delivered_customer_date"], df["order_estimated_delivery_date"])

    # intervalo negativo não é prazo válido: vira nulo (a data original continua na tabela)
    if negativos_como_nulo:
        for coluna in ["approved_ate_carrier_dias", "carrier_ate_deliver_dias"]:
            negativo = df[coluna] < 0
            df.loc[negativo, coluna] = np.nan
            registro.append((f"{coluna}: negativo -> NaN", int(negativo.sum())))

    # atraso (vazio quando o pedido não tem data de entrega)
    df["entrega_atrasada"] = np.where(df["diferenca_previsao_dias"].isnull(), np.nan,
                                      (df["diferenca_previsao_dias"] > 0).astype(float))
    df["postagem_atrasada_vendedor"] = np.where(
        df["order_delivered_carrier_date"].isnull(), np.nan,
        (df["order_delivered_carrier_date"] > df["shipping_limit_date"]).astype(float))

    # prazo_valido = entregue e com os três intervalos calculáveis
    df["prazo_valido"] = (
        entregue
        & df["approved_ate_carrier_dias"].notnull()
        & df["carrier_ate_deliver_dias"].notnull()
        & df["purchase_ate_deliver_dias"].notnull()
    ).astype("int8")
    registro.append(("itens com prazo_valido = 1", int(df["prazo_valido"].sum())))
    return df


def _flagar_outliers(df, limites_outlier, registro):
    # outliers só sinalizados, nenhum registro é removido
    limites_usados = {}
    for coluna in ["approved_ate_carrier_dias", "carrier_ate_deliver_dias", "purchase_ate_deliver_dias"]:
        if limites_outlier == "recalcular":
            valores = df.loc[df["prazo_valido"] == 1, coluna]
            q1, q3 = valores.quantile(0.25), valores.quantile(0.75)
            limite_superior = q3 + 1.5 * (q3 - q1)
        else:
            limite_superior = limites_outlier[coluna]
        limites_usados[coluna] = limite_superior
        nome_flag = "outlier_" + coluna.replace("_dias", "")
        df[nome_flag] = (df[coluna] > limite_superior).astype("int8")
        registro.append((f"{nome_flag} (acima de {limite_superior:.1f} dias)", int(df[nome_flag].sum())))
    return df, limites_usados


def _criar_features(df, registro):
    # features da Frente 2, trazidas para dentro do pipeline para que o CSV final
    # e a amostra da apresentação tenham exatamente as mesmas colunas
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month.astype("Int64")
    df["purchase_weekday"] = df["order_purchase_timestamp"].dt.dayofweek.astype("Int64")

    # mesmo estado (vazio se faltar a UF de um dos lados)
    falta_uf = df["customer_state"].isnull() | df["seller_state"].isnull()
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype("Int64").mask(falta_uf)

    df["delivery_delay_category"] = pd.cut(
        df["diferenca_previsao_dias"],
        bins=[-float("inf"), 0, 3, 7, float("inf")],
        labels=["no_delay_or_early", "1_to_3_days", "4_to_7_days", "over_7_days"],
        right=True,
    ).astype(object)
    registro.append(("features criadas (mês, dia da semana, mesmo estado, faixa de atraso)", len(df)))
    return df


# ---------------------------------------------------------------------------
# 5. Transformações da Frente 2 (codificação, normalização, padronização)
# ---------------------------------------------------------------------------
# Ficam em tabelas SEPARADAS, ligadas à tabela analítica pela chave
# (order_id, order_item_id): o painel continua lendo os valores em dias,
# que são os que o cliente entende.

# as 27 UFs do Brasil: o one-hot gera sempre as mesmas 27 colunas,
# mesmo que a amostra não tenha clientes ou vendedores de algum estado
UFS = ["AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA",
       "PB", "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO"]

# Parâmetros de escala calculados UMA VEZ na base completa (valores não nulos;
# desvio populacional, como o StandardScaler). Mesmo motivo dos limites de
# outlier: um MinMaxScaler ajustado na amostra daria outro mínimo/máximo, e o
# mesmo prazo viraria um número diferente em cada recorte. Na amostra, um valor
# fora da faixa da base completa pode sair um pouco abaixo de 0 ou acima de 1.
PARAMETROS_ESCALA_REFERENCIA = {
    "compra_ate_approved_dias": {"min": 0.000000, "max": 60.452766, "media": 0.440802, "desvio": 0.930105},
    "approved_ate_carrier_dias": {"min": 0.000174, "max": 125.762569, "media": 2.905639, "desvio": 3.543830},
    "carrier_ate_deliver_dias": {"min": 0.000000, "max": 205.190972, "media": 9.193890, "desvio": 8.622829},
    "purchase_ate_deliver_dias": {"min": 0.533414, "max": 209.628611, "media": 12.472631, "desvio": 9.445612},
    "diferenca_previsao_dias": {"min": -146.016123, "max": 188.975081, "media": -11.333149, "desvio": 10.162296},
}
CHAVE = ["order_id", "order_item_id"]


def transformar(tabela, parametros=None):
    """Aplica as transformações da Frente 2 sobre a tabela analítica.

    Devolve um dicionário com três tabelas, todas com a chave
    (order_id, order_item_id) e as mesmas linhas da tabela analítica:
      codificada -> one-hot de customer_state e seller_state (27 + 27 colunas fixas)
      minmax     -> prazos normalizados: (x - mín) / (máx - mín)
      zscore     -> prazos padronizados: (x - média) / desvio
    Prazos ausentes continuam ausentes (não são preenchidos).
    """
    if parametros is None:
        parametros = PARAMETROS_ESCALA_REFERENCIA

    codificada = tabela[CHAVE].copy()
    for lado in ["customer", "seller"]:
        uf = pd.Categorical(tabela[f"{lado}_state"], categories=UFS)
        dummies = pd.get_dummies(uf, prefix=lado, dtype="int8")
        dummies.index = tabela.index
        codificada = pd.concat([codificada, dummies], axis=1)

    minmax = tabela[CHAVE].copy()
    zscore = tabela[CHAVE].copy()
    for coluna, p in parametros.items():
        minmax[coluna] = (tabela[coluna] - p["min"]) / (p["max"] - p["min"])
        zscore[coluna] = (tabela[coluna] - p["media"]) / p["desvio"]

    return {"codificada": codificada, "minmax": minmax, "zscore": zscore}


def diagnostico_selecao(tabela, limite_variancia=0.01, limite_correlacao=0.9):
    """Filtros simples de seleção de atributos (só diagnóstico, nada é removido).

    Variância: calculada sobre os dados NORMALIZADOS (min-max de cada coluna),
    como visto em aula; nos dados originais a variância reflete a unidade, e
    nos padronizados todas valem 1.
    Correlação: pares de colunas numéricas com |r| acima do limite.
    """
    numericas = tabela.drop(columns=CHAVE).select_dtypes(include="number")
    numericas = numericas.loc[:, numericas.notna().any()].astype(float)

    amplitude = (numericas.max() - numericas.min()).replace(0, np.nan)
    normalizadas = (numericas - numericas.min()) / amplitude
    variancia = (normalizadas.var(ddof=0).fillna(0).sort_values()
                 .rename("variancia_normalizada").to_frame())
    variancia["baixa_variancia"] = variancia["variancia_normalizada"] < limite_variancia

    corr = numericas.corr()
    pares = []
    colunas = list(corr.columns)
    for i, a in enumerate(colunas):
        for b in colunas[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) > limite_correlacao:
                pares.append((a, b, round(float(r), 3)))
    pares = (pd.DataFrame(pares, columns=["coluna_a", "coluna_b", "r"])
             .sort_values("r", key=abs, ascending=False, ignore_index=True))
    return {"variancia": variancia, "correlacao": pares}


# ---------------------------------------------------------------------------
# 6. Função principal
# ---------------------------------------------------------------------------

def preprocessar(orders, items, products, customers, sellers,
                 negativos_como_nulo=True, limites_outlier=None, com_transformacoes=False):
    """Recebe as 5 tabelas BRUTAS da Olist e devolve a tabela analítica final.

    Parâmetros
    ----------
    negativos_como_nulo : bool
        Intervalos negativos (datas fora de ordem) viram NaN. Padrão True.
    limites_outlier : None | "recalcular" | dict
        None usa LIMITES_OUTLIER_REFERENCIA (base completa); "recalcular" usa o
        IQR dos dados recebidos; um dict permite informar outros limites.
    com_transformacoes : bool
        False (padrão) devolve só a tabela analítica. True devolve
        (tabela, transformacoes), em que transformacoes = transformar(tabela).

    Retorno
    -------
    DataFrame com COLUNAS_FINAIS, uma linha por item, ordenado por
    (order_id, order_item_id). Em df.attrs ficam:
      registro -> lista (etapa, linhas afetadas); ver_registro(df) mostra como tabela
      limites_outlier -> limites efetivamente usados
    """
    if limites_outlier is None:
        limites_outlier = LIMITES_OUTLIER_REFERENCIA
    registro = []   # (etapa, quantidade de linhas afetadas)

    # cópias: o pipeline nunca altera os DataFrames que recebeu
    tabelas = {
        "orders": padronizar_nomes(orders),
        "items": padronizar_nomes(items),
        "products": padronizar_nomes(products),
        "customers": padronizar_nomes(customers),
        "sellers": padronizar_nomes(sellers),
    }
    validar_entrada(tabelas)
    for nome, df in tabelas.items():
        registro.append((f"{nome}: linhas recebidas", len(df)))

    tabelas = _padronizar_textos(tabelas, registro)
    tabelas = _converter_numericos(tabelas, registro)
    tabelas = _remover_duplicatas(tabelas, registro)
    orders, items = _tratar_datas(tabelas["orders"], tabelas["items"], registro)
    products, customers, sellers = _limpar_dimensoes(
        tabelas["products"], tabelas["customers"], tabelas["sellers"], registro)

    df = _montar_tabela_analitica(items, orders, customers, sellers, products, registro)
    df, entregue = _flagar_datas_fora_de_ordem(df)
    df = _calcular_prazos(df, entregue, negativos_como_nulo, registro)
    df, limites_usados = _flagar_outliers(df, limites_outlier, registro)
    df = _criar_features(df, registro)

    # ordem fixa de colunas e de linhas -> a saída não depende da ordem da entrada
    df = (df[COLUNAS_FINAIS]
          .sort_values(["order_id", "order_item_id"], kind="mergesort")
          .reset_index(drop=True))
    df["order_item_id"] = df["order_item_id"].astype("Int64")

    # conferências finais
    erros = validar_saida(df)
    assert not erros, "tabela analítica com problemas: " + "; ".join(erros)

    registro.append(("tabela analítica: linhas finais", len(df)))
    # attrs guarda só tipos simples (lista/dict): um DataFrame dentro de attrs
    # faz merge/concat posteriores com a tabela darem erro no pandas 2+.
    df.attrs["registro"] = [(etapa, int(linhas)) for etapa, linhas in registro]
    df.attrs["limites_outlier"] = {k: float(v) for k, v in limites_usados.items()}
    if com_transformacoes:
        return df, transformar(df)
    return df


# ---------------------------------------------------------------------------
# 7. Conferência e reprodutibilidade
# ---------------------------------------------------------------------------

def validar_saida(df):
    """Lista de problemas da tabela analítica (lista vazia = tudo certo)."""
    erros = []
    if list(df.columns) != COLUNAS_FINAIS:
        erros.append("colunas fora do padrão")
    if df.duplicated(["order_id", "order_item_id"]).any():
        erros.append("chave (order_id, order_item_id) duplicada")
    for coluna in COLUNAS_DATAS_ORDERS + ["shipping_limit_date"]:
        if not pd.api.types.is_datetime64_any_dtype(df[coluna]):
            erros.append(f"{coluna} não é datetime")
    if (df[["approved_ate_carrier_dias", "carrier_ate_deliver_dias"]] < 0).any().any():
        erros.append("prazo negativo")
    if df["product_category_name"].isnull().any():
        erros.append("categoria nula")
    if (df["product_weight_g"] == 0).any():
        erros.append("peso igual a zero")
    for coluna in [c for c in df.columns if c.startswith(("flag_", "outlier_")) or c == "prazo_valido"]:
        if not df[coluna].isin([0, 1]).all():
            erros.append(f"{coluna} com valor diferente de 0/1")
    return erros


def ver_registro(df):
    """Registro do pipeline como tabela (base para o diário de decisões)."""
    return pd.DataFrame(df.attrs["registro"], columns=["etapa", "linhas"])


def assinatura(df):
    """Impressão digital da tabela: mesmo conteúdo -> mesmo número.

    Serve para mostrar ao vivo que rodar o pipeline duas vezes (ou com as
    linhas embaralhadas) gera exatamente a mesma tabela.
    """
    return int(pd.util.hash_pandas_object(df, index=True).sum() % (10 ** 12))


# ---------------------------------------------------------------------------
# 8. Execução pelo terminal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de pré-processamento Olist (briefing 1)")
    parser.add_argument("--dados", default=None, help="pasta com os CSVs brutos da Olist (padrão: procura sozinho)")
    parser.add_argument("--saida", default="tabela_analitica.csv", help="arquivo CSV de saída")
    parser.add_argument("--transformacoes", action="store_true",
                        help="também grava as tabelas codificada, minmax e zscore")
    args = parser.parse_args()

    brutos = carregar_brutos(args.dados)
    tabela, transformacoes = preprocessar(**brutos, com_transformacoes=True)
    tabela.to_csv(args.saida, index=False)
    if args.transformacoes:
        base = os.path.splitext(args.saida)[0]
        for nome, t in transformacoes.items():
            t.to_csv(f"{base}_{nome}.csv", index=False)
            print(f"Gravada: {base}_{nome}.csv {t.shape}")

    pd.set_option("display.width", 120)
    print(ver_registro(tabela).to_string(index=False))
    print(f"\nTabela analítica: {tabela.shape[0]} linhas x {tabela.shape[1]} colunas")
    print(f"Assinatura: {assinatura(tabela)}")
    print(f"Salva em: {args.saida} ({os.path.getsize(args.saida) / 1e6:.1f} MB)")
