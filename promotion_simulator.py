"""Read-only commercial promotion scenarios, using validated historical cuts."""
from __future__ import annotations

import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Scenario:
    price: float
    units: float
    cost: float
    support: float
    fixed_fee: float = 0.0
    variable_fee: float = 0.0

    def __post_init__(self):
        values = (self.price, self.units, self.cost, self.support, self.fixed_fee, self.variable_fee)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Los datos deben ser números finitos.")
        if self.price <= 0 or self.units <= 0 or self.cost <= 0:
            raise ValueError("Precio, unidades y costo deben ser mayores que cero.")
        if not 0 <= self.support <= self.price or self.fixed_fee < 0 or self.variable_fee < 0:
            raise ValueError("El aporte no puede superar el precio de venta; los cargos no pueden ser negativos.")

    @property
    def net_price(self):
        return self.price - self.support

    @property
    def revenue(self):
        return self.net_price * self.units

    @property
    def unit_contribution(self):
        return self.net_price - self.cost - self.variable_fee

    @property
    def contribution(self):
        return self.unit_contribution * self.units - self.fixed_fee

    @property
    def margin(self):
        return self.contribution / self.revenue if self.revenue > 0 else None

    def required_units(self, target):
        if self.unit_contribution <= 0:
            return None
        return math.ceil(max(0, target + self.fixed_fee) / self.unit_contribution - 1e-9)

    def max_support(self, min_margin):
        """Maximum provider funding per unit at projected volume, before tax."""
        if not 0 <= min_margin < 1:
            raise ValueError("Margen objetivo inválido.")
        return self.price - (self.cost + self.variable_fee + self.fixed_fee / self.units) / (1 - min_margin)


def render_promotion_simulator(profit_store, company, profitability_lines):
    import pandas as pd
    import plotly.express as px
    import streamlit as st

    st.title(f"Simulador de promociones · {company}")
    st.caption("Decidir antes de negociar. Escenarios de contribución comercial sin IVA; no modifican facturas, precios, forecast ni costos.")
    st.info("El descuento al consumidor no siempre es el aporte del proveedor. El simulador usa solo el costo que realmente asume nuestra empresa.")
    prefix = f"promo_{company.lower()}"
    months = profit_store.get("months", {})
    # Match the existing Rentabilidad convention and the selected global company.
    cuts = {}
    for key, cut in months.items():
        is_dislub = "::DISLUB_EL_PINO" in key
        if is_dislub != (company == "DISLUB"):
            continue
        if not cut.get("invoices", pd.DataFrame()).empty and not cut.get("costs", pd.DataFrame()).empty:
            cuts[key] = cut
    source = st.radio("Base del escenario", ["Corte guardado de Rentabilidad", "Entrada manual (supuestos)"], horizontal=True,
                      index=0 if cuts else 1, key=prefix+"_source")
    baseline = {}
    context = prefix+"_manual"
    if source == "Corte guardado de Rentabilidad":
        if not cuts:
            st.warning("No hay cortes guardados con facturas y costos. Seleccione Entrada manual o cargue el corte en Rentabilidad.")
            return
        cut_key = st.selectbox("Mes histórico", sorted(cuts, reverse=True), format_func=lambda x: x.split("::")[0], key=prefix+"_month")
        cut = cuts[cut_key]
        try:
            data = profitability_lines(cut["invoices"].copy(), cut["costs"].copy())
            data["date"] = pd.to_datetime(data["date"], errors="coerce")
            data = data[data["date"].dt.to_period("M").astype(str).eq(cut_key.split("::")[0])].copy()
            if company == "ZICO":
                data = data[~data["customer"].eq("DISLUB / EL PINO")]
        except Exception as exc:
            st.error(f"No se pudo leer el corte guardado: {exc}")
            return
        if data.empty:
            st.warning("No hay ventas externas válidas en el corte elegido.")
            return
        customer = st.selectbox("Cliente", sorted(data["customer"].dropna().unique()), key=prefix+"_customer")
        source_data = data[data["customer"].eq(customer)]
        by_sku = source_data[["code","product"]].dropna(subset=["code"]).drop_duplicates("code")
        options = dict(zip(by_sku["code"], by_sku["product"]))
        if not options:
            st.warning("El cliente no tiene SKU identificables.")
            return
        sku = st.selectbox("Producto", sorted(options), format_func=lambda x: f"{x} · {options[x]}", key=prefix+"_sku")
        rows = source_data[source_data["code"].eq(sku)]
        if rows.empty or rows["unit_cost"].isna().any() or rows["unit_cost"].le(0).any() or rows["unit_cost"].nunique() != 1:
            st.error("Costo ausente, cero o ambiguo para este SKU. No asumimos costo cero.")
            return
        if rows[["quantity", "net_sales"]].isna().any().any():
            st.error("Hay cantidades o ventas no válidas en el corte.")
            return
        qty, net = rows["quantity"].sum(), rows["net_sales"].sum()
        if not math.isfinite(qty) or not math.isfinite(net) or qty <= 0 or net <= 0:
            st.error("Volumen o venta neta no positivos. Revise facturas y notas de crédito.")
            return
        baseline = {"price": float(net/qty), "units":float(qty), "cost":float(rows["unit_cost"].iloc[0])}
        context = f"{prefix}_{cut_key}_{customer}_{sku}"
        last_date = data["date"].max().strftime("%d/%m/%Y")
        st.caption(f"Base: {cut_key.split('::')[0]} · última factura del corte {last_date} · unidades y ventas netas de NC incluidas. "
                   f"UdM de costos: {rows['uom'].iloc[0]}. Compruebe que la promoción usa la misma unidad. "
                   "Ajuste el volumen base al período real de campaña; no se extrapolan meses incompletos.")
    else:
        st.caption("Modo manual: no se presentan los supuestos como ventas históricas ni costos confirmados.")
        st.text_input("Cliente", key=prefix+"_manual_client")
        st.text_input("SKU / producto", key=prefix+"_manual_product")

    st.subheader("1. Escenario sin promoción")
    c1,c2,c3 = st.columns(3)
    p = c1.number_input("Precio neto al cliente por unidad ($ sin IVA)", min_value=0.0, value=baseline.get("price"), format="%.5f", key=context+"_price")
    cost = c2.number_input("Costo unitario ($ sin IVA)", min_value=0.0, value=baseline.get("cost"), format="%.5f", key=context+"_cost")
    q = c3.number_input("Volumen base para el mismo período", min_value=0.0, value=baseline.get("units"), format="%.2f", key=context+"_q")

    st.subheader("2. Mecánica y aporte")
    mechanic = st.radio("Cómo se define nuestro aporte", ["% sobre nuestro precio neto", "Descuento consumidor compartido"], horizontal=True, key=context+"_mechanic")
    if mechanic == "% sobre nuestro precio neto":
        rate = st.slider("Aporte adicional del proveedor sobre precio neto (%)", 0.0, 100.0, 15.0, 1.0, key=context+"_rate") / 100
        support = p*rate if p is not None else None
    else:
        d1,d2,d3 = st.columns(3)
        shelf = d1.number_input("PVP normal sin IVA ($ por unidad)", min_value=0.0, value=None, format="%.4f", key=context+"_shelf")
        disc = d2.slider("Descuento efectivo al consumidor (%)", 0., 100., 25., 1., key=context+"_consumer")/100
        share = d3.slider("Parte del descuento financiada por proveedor (%)", 0., 100., 50., 1., key=context+"_share")/100
        support = shelf*disc*share if shelf is not None and shelf > 0 else None
        st.caption("2×1 equivalente al 50% si ambas unidades tienen igual precio; ingrese solo la parte financiada por proveedor. Verifique impuestos y acuerdo con la cadena.")
        if support is not None:
            st.write(f"Proveedor: ${support:,.4f}/unidad · Cadena: ${shelf*disc*(1-share):,.4f}/unidad")
    e1,e2,e3 = st.columns(3)
    fixed = e1.number_input("Inversión fija adicional ($)", min_value=0.0, value=0.0, key=context+"_fixed")
    extra_unit = e2.number_input("Costo variable adicional por unidad ($)", min_value=0.0, value=0.0, format="%.4f", key=context+"_variable")
    min_margin = e3.number_input("Margen de contribución mínimo (%)", min_value=0.0, max_value=99.9, value=25.0, step=1.0, key=context+"_target")/100
    st.caption("Incluya cargos de campaña solo si no están incorporados en el precio neto o costo. No es margen neto del P&G.")
    st.subheader("3. Proyección de volumen")
    a,b,c = st.columns(3)
    lifts = [a.number_input("Conservador: variación (%)", min_value=-99., value=10., step=5., key=context+"_low"),
             b.number_input("Esperado: variación (%)", min_value=-99., value=30., step=5., key=context+"_mid"),
             c.number_input("Optimista: variación (%)", min_value=-99., value=60., step=5., key=context+"_high")]
    if not all(v is not None for v in (p,cost,q,support)) or min(p,cost,q) <= 0:
        st.warning("Complete precio, costo, volumen y aporte válidos para calcular. No se inventan datos.")
        return
    if lifts != sorted(lifts):
        st.error("Las variaciones deben estar ordenadas de conservadora a optimista.")
        return
    try:
        base = Scenario(p,q,cost,0.)
        scenarios = [Scenario(p,q*(1+lift/100),cost,support,fixed,extra_unit) for lift in lifts]
    except ValueError as exc:
        st.error(str(exc))
        return

    expected = scenarios[1]
    st.subheader("4. Resultado de la negociación")
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Precio neto promocional", f"${expected.net_price:,.4f}", f"-${support:,.4f}/ud", delta_color="inverse")
    k2.metric("Venta neta esperada", f"${expected.revenue:,.2f}", f"{expected.revenue-base.revenue:+,.2f}")
    k3.metric("Contribución esperada", f"${expected.contribution:,.2f}", f"{expected.contribution-base.contribution:+,.2f}")
    k4.metric("Margen de contribución", "Sin venta neta" if expected.margin is None else f"{expected.margin:.1%}",
              None if expected.margin is None else f"{(expected.margin-base.margin)*100:+.1f} pp")
    needed = expected.required_units(base.contribution) if base.contribution >= 0 else None
    max_funding = expected.max_support(min_margin)
    if expected.unit_contribution <= 0:
        st.error("No conviene: cada unidad promocionada pierde dinero o no aporta. Vender más no resuelve el problema.")
    elif base.contribution < 0:
        st.error("La base ya genera pérdida. Revise precio y costo antes de negociar promoción.")
    elif expected.contribution >= base.contribution and expected.margin is not None and expected.margin >= min_margin:
        st.success("🟢 Escenario esperado cumple margen y conserva o mejora la contribución frente a la base. Validar volumen, stock y condiciones antes de acordar.")
    else:
        st.warning("🟡 No cumple el margen mínimo o reduce la contribución frente a la base. Renegociar aporte, inversión o volumen.")
    if needed is not None:
        st.write(f"**Volumen mínimo para mantener la contribución base:** {needed:,.0f} unidades · aumento requerido {(needed/q-1):+.1%}.")
    if max_funding < 0:
        st.write("**Margen mínimo:** no es alcanzable ni con aporte cero bajo estos supuestos.")
    else:
        st.write(f"**Aporte máximo para cumplir el margen objetivo:** ${max_funding:,.4f}/unidad ({max_funding/p:.1%} de nuestro precio neto), al volumen esperado.")
    labels = ["Sin promoción","Conservador","Esperado","Optimista"]
    records = []
    for label, sc in zip(labels, [base]+scenarios):
        records.append({"Escenario":label, "Unidades":sc.units,"Venta neta":sc.revenue,
                        "Contribución":sc.contribution,"Margen (%)":None if sc.margin is None else 100*sc.margin,
                        "Δ contribución":sc.contribution-base.contribution})
    df = pd.DataFrame(records)
    graph = df.melt(id_vars="Escenario", value_vars=["Venta neta","Contribución"], var_name="Indicador", value_name="USD")
    f = px.bar(graph, x="Escenario", y="USD", color="Indicador", barmode="group", text_auto=".2s",
               color_discrete_sequence=["#2878a0","#23a36d"], category_orders={"Escenario":labels})
    f.update_layout(title="Facturar más no siempre significa ganar más", yaxis_title="USD sin IVA")
    st.plotly_chart(f, width="stretch")
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Unidades":st.column_config.NumberColumn(format="%.2f"),
        "Venta neta":st.column_config.NumberColumn(format="$%.2f"),
        "Contribución":st.column_config.NumberColumn(format="$%.2f"),
        "Margen (%)":st.column_config.NumberColumn(format="%.1f%%"),
        "Δ contribución":st.column_config.NumberColumn(format="$%.2f")})
    st.download_button("Descargar comparación CSV", df.to_csv(index=False).encode("utf-8-sig"), file_name="simulacion_promocion.csv", mime="text/csv", key=context+"_download")
    st.caption("Proyección de sensibilidad, no predicción causal de demanda. Validar elasticidad con sell-out comparable, disponibilidad, alcance y capacidad.")
