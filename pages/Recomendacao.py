# [IA] registro 7
##recomendação por região.
import numpy as np
import plotly.express as px
import streamlit as st

from utils import NOME_UF, agregar_por_pedido, fmt_pct, preparar_analise

st.set_page_config(page_title="Recomendação", layout="wide")
st.title("Qual ponto atacar em cada região?")
st.caption("Pergunta 3 · vendedor × transportadora")

_, df_validos, _, _ = preparar_analise(key_sufixo="p3")

if df_validos.empty:
    st.warning("Sem dados para os filtros selecionados.")
    st.stop()

pedidos = agregar_por_pedido(df_validos)

resumo = (
    pedidos.groupby("customer_state")
    .agg(
        pedidos=("order_id", "nunique"),
        atraso=("entrega_atrasada", "mean"),
        postagem_atrasada=("postagem_atrasada_vendedor", "mean"),
    )
)

sub = pedidos[pedidos["postagem_atrasada_vendedor"] == 0]
transp = sub.groupby("customer_state")["entrega_atrasada"].mean().rename("transportadora_atrasou")
resumo = resumo.join(transp)
resumo["transportadora_atrasou"] = resumo["transportadora_atrasou"].fillna(0.0)

resumo["ponto_de_ataque"] = np.where(
    resumo["postagem_atrasada"] >= resumo["transportadora_atrasou"],
    "Vendedor (postagem)",
    "Transportadora (transporte)",
)

resumo = resumo.sort_values("atraso", ascending=False).reset_index()
resumo["estado"] = resumo["customer_state"].map(NOME_UF).fillna(resumo["customer_state"])

st.subheader("Contribuição de cada elo no atraso")
plot_df = resumo.head(15).melt(
    id_vars=["customer_state", "estado"],
    value_vars=["postagem_atrasada", "transportadora_atrasou"],
    var_name="origem", value_name="taxa",
)
plot_df["origem"] = plot_df["origem"].map(
    {"postagem_atrasada": "Vendedor postou atrasado", "transportadora_atrasou": "Transportadora atrasou"}
)

fig = px.bar(
    plot_df, x="taxa", y="estado", color="origem", orientation="h", barmode="group",
    labels={"taxa": "Taxa", "estado": "", "origem": "Origem do atraso"},
    color_discrete_map={"Vendedor postou atrasado": "#d62728", "Transportadora atrasou": "#1f77b4"},
)
fig.update_layout(yaxis=dict(autorange="reversed"), height=560, xaxis_tickformat=".0%")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Recomendação por estado")
tabela = resumo.copy()
tabela["atraso_pct"] = (tabela["atraso"] * 100).round(2)
tabela["postagem_atrasada_pct"] = (tabela["postagem_atrasada"] * 100).round(2)
tabela["transportadora_atrasou_pct"] = (tabela["transportadora_atrasou"] * 100).round(2)

st.dataframe(
    tabela[["customer_state", "estado", "pedidos", "atraso_pct", "postagem_atrasada_pct", "transportadora_atrasou_pct", "ponto_de_ataque"]].rename(
        columns={"customer_state": "UF", "estado": "Estado", "pedidos": "Pedidos", 
                 "atraso_pct": "Atraso (%)", "postagem_atrasada_pct": "Vendedor atrasou (%)", 
                 "transportadora_atrasou_pct": "Transportadora atrasou (%)", "ponto_de_ataque": "Ponto de ataque"}
    ),
    hide_index=True, use_container_width=True,
)

st.subheader("Recomendação executiva")
for _, linha in resumo.head(3).iterrows():
    st.markdown(
        f"- **{linha['customer_state']} – {linha['estado']}**: "
        f"taxa de atraso {fmt_pct(linha['atraso'])}; "
        f"vendedor atrasou {fmt_pct(linha['postagem_atrasada'])}; "
        f"transportadora atrasou {fmt_pct(linha['transportadora_atrasou'])}. "
        f"Atacar: **{linha['ponto_de_ataque']}**."
    )