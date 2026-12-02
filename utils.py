"""
utils.py - funções compartilhadas pelo painel do Briefing 1 (Frente 4).

Lê a tabela_analitica.csv gerada pelo pipeline.py da Frente 3 e centraliza
filtros, validações e helpers usados em mais de uma página.
"""

import os
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st

CAMINHO_PADRAO = "tabela_analitica.csv"

COLUNAS_DATA = [
    "order_purchase_timestamp",
    "order_approved_at",
    "shipping_limit_date",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

COLUNAS_OBRIGATORIAS = [
    "order_id",
    "order_item_id",
    "customer_state",
    "seller_state",
    "order_purchase_timestamp",
    "order_estimated_delivery_date",
    "entrega_atrasada",
    "postagem_atrasada_vendedor",
    "prazo_valido",
]

PRAZOS_DIAS = [
    "purchase_ate_approve_dias",
    "approve_ate_carrier_dias",
    "carrier_ate_deliver_dias",
    "purchase_ate_deliver_dias",
    "shipping_limit_ate_carrier_dias",
]

NOME_UF = {
    "AC": "Acre", "AL": "Alagoas", "AM": "Amazonas", "AP": "Amapá",
    "BA": "Bahia", "CE": "Ceará", "DF": "Distrito Federal", "ES": "Espírito Santo",
    "GO": "Goiás", "MA": "Maranhão", "MG": "Minas Gerais", "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso", "PA": "Pará", "PB": "Paraíba", "PE": "Pernambuco",
    "PI": "Piauí", "PR": "Paraná", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RO": "Rondônia", "RR": "Roraima", "RS": "Rio Grande do Sul", "SC": "Santa Catarina",
    "SE": "Sergipe", "SP": "São Paulo", "TO": "Tocantins",
}

@st.cache_data(show_spinner="Carregando tabela_analitica.csv...")
def carregar_tabela(caminho: str = CAMINHO_PADRAO) -> pd.DataFrame:
    if not os.path.exists(caminho):
        raise FileNotFoundError(
            f"'{caminho}' não encontrado. Coloque o arquivo na mesma pasta do app."
        )
    df = pd.read_csv(caminho, low_memory=False)
    for coluna in COLUNAS_DATA:
        if coluna in df.columns:
            df[coluna] = pd.to_datetime(df[coluna], errors="coerce")
    return df

def colunas_faltando(df: pd.DataFrame, exigidas: Iterable[str] = COLUNAS_OBRIGATORIAS) -> list[str]:
    return [c for c in exigidas if c not in df.columns]

def prazos_disponiveis(df: pd.DataFrame) -> list[str]:
    return [c for c in PRAZOS_DIAS if c in df.columns]

def filtrar_prazo_valido(df: pd.DataFrame) -> pd.DataFrame:
    if "prazo_valido" not in df.columns:
        return df.copy()
    return df[df["prazo_valido"] == 1].copy()

def filtro_periodo(df: pd.DataFrame, key: str = "periodo"):
    datas = df["order_purchase_timestamp"].dropna()
    if datas.empty:
        return df, (None, None)

    data_min, data_max = datas.min().date(), datas.max().date()
    intervalo = st.sidebar.date_input(
        "📅 Período da Compra",
        value=(data_min, data_max),
        min_value=data_min,
        max_value=data_max,
        key=key,
    )
    if isinstance(intervalo, tuple) and len(intervalo) == 2:
        inicio, fim = intervalo
    else:
        inicio, fim = data_min, data_max

    mascara = (df["order_purchase_timestamp"].dt.date >= inicio) & (df["order_purchase_timestamp"].dt.date <= fim)
    return df[mascara], (inicio, fim)

def filtro_uf(df: pd.DataFrame, coluna: str, rotulo: str, key: str):
    if coluna not in df.columns:
        return df, []
    
    siglas = sorted(df[coluna].dropna().unique().tolist())
    opcoes = [f"{s} – {NOME_UF.get(s, s)}" for s in siglas]
    
    escolhidas = st.sidebar.multiselect(rotulo, options=opcoes, default=opcoes, key=key)
    siglas_escolhidas = [s.split(" – ")[0] for s in escolhidas]
    
    if not siglas_escolhidas:
        return df.iloc[0:0], []
    return df[df[coluna].isin(siglas_escolhidas)], siglas_escolhidas

def preparar_analise(caminho: str = CAMINHO_PADRAO, key_sufixo: str = ""):
    """Carrega e aplica os dois filtros globais: Data e UF."""
    df = carregar_tabela(caminho)
    
    # 1. Filtro de Data
    df, intervalo = filtro_periodo(df, key=f"data_{key_sufixo}")
    
    # 2. Filtro de UF (Estado do Cliente)
    df, ufs = filtro_uf(df, "customer_state", "📍 Estados (UF)", key=f"uf_{key_sufixo}")
    
    # 3. Filtro de Prazo Válido
    df_validos = filtrar_prazo_valido(df)
    
    return df, df_validos, intervalo, ufs

def agregar_por_pedido(df: pd.DataFrame) -> pd.DataFrame:
    if "order_id" not in df.columns:
        return df.copy()

    aggs = {}
    for col in df.columns:
        if col == "order_id":
            continue
        if col in {"entrega_atrasada", "postagem_atrasada_vendedor", "prazo_valido"}:
            aggs[col] = "max"
        elif col in prazos_disponiveis(df):
            aggs[col] = "mean"
        elif col in {"customer_state", "seller_state"}:
            aggs[col] = "first"

    if not aggs:
        return df.groupby("order_id", as_index=False).first()

    return df.groupby("order_id", as_index=False).agg(aggs)

def classificar_origem_atraso(df: pd.DataFrame) -> pd.Series:
    if not {"entrega_atrasada", "postagem_atrasada_vendedor"}.issubset(df.columns):
        return pd.Series(["Indefinido"] * len(df), index=df.index)

    categoria = np.select(
        [
            df["entrega_atrasada"].fillna(0).eq(0),
            df["postagem_atrasada_vendedor"].fillna(0).eq(1),
        ],
        ["Sem atraso", "Vendedor postou atrasado"],
        default="Transportadora atrasou",
    )
    return pd.Series(categoria, index=df.index)

def fmt_pct(x, casas: int = 1) -> str:
    if x is None or pd.isna(x):
        return "–"
    return f"{x * 100:.{casas}f}%".replace(".", ",")

def fmt_dias(x, casas: int = 1) -> str:
    if x is None or pd.isna(x):
        return "–"
    return f"{x:.{casas}f} dias".replace(".", ",")