"""app.py — entrada do painel do Briefing 1 (Frente 4)."""
import streamlit as st

from utils import (
    agregar_por_pedido,
    carregar_tabela,
    colunas_faltando,
    preparar_analise,
    fmt_pct,
)

st.set_page_config(
    page_title="Olist · Briefing 1",
    page_icon="🚚",
    layout="wide",
)

st.title("Olist · Onde está o atraso?")
st.caption("Briefing 1 · Diretoria de Logística · Painel da Frente 4")

try:
    df = carregar_tabela()
except FileNotFoundError as erro:
    st.error(str(erro))
    st.stop()

faltando = colunas_faltando(df)
if faltando:
    st.error(f"A tabela não tem as colunas: {', '.join(faltando)}")
    st.stop()

# Aplica filtros (Data e UF)
df_filtrado, df_validos, intervalo, ufs = preparar_analise(key_sufixo="home")

if df_filtrado.empty:
    st.warning("Nenhum dado encontrado com os filtros selecionados.")
    st.stop()

pedidos = agregar_por_pedido(df_filtrado)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pedidos analisados", f"{len(pedidos):,}".replace(",", "."))
c2.metric("Pedidos válidos", fmt_pct(pedidos["prazo_valido"].mean()))
c3.metric("Taxa de atraso", fmt_pct(pedidos["entrega_atrasada"].mean()))
c4.metric("Atraso na postagem", fmt_pct(pedidos["postagem_atrasada_vendedor"].mean()))

st.markdown("---")
st.subheader("As três perguntas do Briefing 1")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("### 1. Onde está o atraso?\nNo despacho do vendedor ou no transporte.\n\nPágina **Onde está o atraso?**")
with col_b:
    st.markdown("### 2. Quais estados mais sofrem?\nRanking de taxa de atraso por UF.\n\nPágina **Atrasos por estado**")
with col_c:
    st.markdown("### 3. Qual ponto atacar?\nRecomendação por região.\n\nPágina **Recomendação**")