# [IA] registro 7
##atraso por estado do cliente
import plotly.express as px
import streamlit as st

from utils import NOME_UF, agregar_por_pedido, preparar_analise

st.set_page_config(page_title="Atrasos por estado", layout="wide")
st.title("Atrasos por estado")
st.caption("Pergunta 2 · estados que mais sofrem")

_, df_validos, _, _ = preparar_analise(key_sufixo="p2")

if df_validos.empty:
    st.warning("Sem dados para os filtros selecionados.")
    st.stop()

pedidos = agregar_por_pedido(df_validos)

agg = {
    "pedidos": ("order_id", "nunique"),
    "taxa_atraso": ("entrega_atrasada", "mean"),
    "taxa_postagem_atrasada": ("postagem_atrasada_vendedor", "mean"),
}

resumo = (
    pedidos.groupby("customer_state").agg(**agg)
    .sort_values("taxa_atraso", ascending=False)
    .reset_index()
)
resumo["estado"] = resumo["customer_state"].map(NOME_UF).fillna(resumo["customer_state"])

top = resumo.head(15).copy()
fig = px.bar(
    top, x="taxa_atraso", y="estado", orientation="h",
    text=top["taxa_atraso"].map(lambda v: f"{v*100:.1f}%".replace(".", ",")),
    labels={"taxa_atraso": "Taxa de atraso", "estado": ""},
    title="Top 15 estados com maior taxa de atraso",
    color="taxa_atraso", color_continuous_scale="Reds",
)
fig.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False, height=520, xaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Ranking completo")
tabela = resumo.copy()
tabela["taxa_atraso_pct"] = (tabela["taxa_atraso"] * 100).round(2)
tabela["taxa_postagem_atrasada_pct"] = (tabela["taxa_postagem_atrasada"] * 100).round(2)

st.dataframe(
    tabela[["customer_state", "estado", "pedidos", "taxa_atraso_pct", "taxa_postagem_atrasada_pct"]].rename(
        columns={"customer_state": "UF", "estado": "Estado", "pedidos": "Pedidos", 
                 "taxa_atraso_pct": "Atraso (%)", "taxa_postagem_atrasada_pct": "Postagem atrasada (%)"}
    ),
    hide_index=True, use_container_width=True,
)