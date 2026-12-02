# [IA] registro 7
##onde tá o atraso
import plotly.express as px
import streamlit as st

from utils import (
    agregar_por_pedido,
    classificar_origem_atraso,
    fmt_dias,
    fmt_pct,
    prazos_disponiveis,
    preparar_analise,
)

st.set_page_config(page_title="Onde está o atraso?", layout="wide")
st.title("Onde está o atraso?")
st.caption("Pergunta 1 · despacho pelo vendedor × transporte")

_, df_validos, _, _ = preparar_analise(key_sufixo="p1")

if df_validos.empty:
    st.warning("Não há pedidos válidos para os filtros selecionados.")
    st.stop()

pedidos = agregar_por_pedido(df_validos)

st.subheader("Decomposição do tempo (média por pedido)")
prazos = prazos_disponiveis(pedidos)

if prazos:
    medias = pedidos[prazos].mean().dropna()
    if not medias.empty:
        fig = px.bar(
            x=medias.values, y=medias.index, orientation="h",
            labels={"x": "Dias", "y": "Prazo"},
            text=[f"{v:.1f}".replace(".", ",") for v in medias.values],
            color=medias.values, color_continuous_scale="Blues",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

st.subheader("Atribuição dos atrasos")
atrasados = pedidos[pedidos["entrega_atrasada"] == 1]

if atrasados.empty:
    st.success("Nenhum pedido atrasado nos filtros atuais.")
    st.stop()

categoria = classificar_origem_atraso(atrasados).value_counts().reset_index()
categoria.columns = ["origem", "pedidos"]
categoria["pct"] = categoria["pedidos"] / categoria["pedidos"].sum()

col_pizza, col_metricas = st.columns([3, 2])

with col_pizza:
    fig = px.pie(
        categoria, values="pedidos", names="origem", hole=0.45,
        title=f"Entre {len(atrasados):,} pedidos atrasados".replace(",", "."),
        color="origem",
        color_discrete_map={"Vendedor postou atrasado": "#d62728", "Transportadora atrasou": "#1f77b4"},
    )
    st.plotly_chart(fig, use_container_width=True)

with col_metricas:
    vendedor = categoria.loc[categoria["origem"] == "Vendedor postou atrasado", "pct"]
    transp = categoria.loc[categoria["origem"] == "Transportadora atrasou", "pct"]
    st.metric("Vendedor postou atrasado", fmt_pct(vendedor.iloc[0] if not vendedor.empty else 0.0))
    st.metric("Transportadora atrasou", fmt_pct(transp.iloc[0] if not transp.empty else 0.0))