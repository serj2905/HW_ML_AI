from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


FUELS = {
    "Diesel": "Дизель",
    "Petrol": "Бензин",
    "CNG": "Метан",
    "LPG": "Пропан-бутан",
}


@st.cache_data
def load_eda():
    return pd.read_csv(Path(__file__).parent / "data" / "eda.csv.gz")


def number(value):
    return f"{value:,.0f}".replace(",", " ")


def price_histogram(prices):
    counts = prices.div(1000).value_counts().rename_axis("price").reset_index(name="cars")
    bins = alt.Bin(maxbins=30)
    return alt.Chart(counts).mark_bar().encode(
        x=alt.X("price:Q", bin=bins, title="Цена, тыс. ₹"),
        y=alt.Y("sum(cars):Q", title="Автомобили", axis=alt.Axis(tickMinStep=1)),
        tooltip=[
            alt.Tooltip("price:Q", bin=bins, title="Цена, тыс. ₹"),
            alt.Tooltip("sum(cars):Q", title="Автомобили", format=",d"),
        ],
    ).properties(height=260)


def price_by_year(cars):
    prices = cars.groupby("year")["selling_price"]
    annual = prices.quantile([0.25, 0.5, 0.75]).unstack().div(1000)
    annual.columns = ["lower", "median", "upper"]
    annual["count"] = prices.size()
    base = alt.Chart(annual.reset_index()).encode(
        x=alt.X(
            "year:Q", title="Год выпуска", scale=alt.Scale(zero=False),
            axis=alt.Axis(format="d", tickMinStep=1),
        ),
        tooltip=[
            alt.Tooltip("year:Q", title="Год выпуска", format="d"),
            alt.Tooltip("count:Q", title="Автомобили"),
            alt.Tooltip("median:Q", title="Медиана, тыс. ₹", format=",.1f"),
            alt.Tooltip("lower:Q", title="25-й процентиль, тыс. ₹", format=",.1f"),
            alt.Tooltip("upper:Q", title="75-й процентиль, тыс. ₹", format=",.1f"),
        ],
    )
    interval = base.mark_rule(strokeWidth=4, opacity=0.4).encode(
        y=alt.Y("lower:Q", title="Цена, тыс. ₹"), y2="upper:Q"
    )
    median = base.mark_point(filled=True, size=48).encode(
        y=alt.Y("median:Q", title="Цена, тыс. ₹")
    )
    return (interval + median).properties(height=260)


def render_eda():
    cars = load_eda()
    st.header("Обучающая выборка")
    st.caption("Автомобили индийского рынка. Повторные записи с одинаковыми признаками удалены.")
    options = {"Все": "Все", **FUELS}
    fuel = st.selectbox("Топливо выборки", options, format_func=options.get)
    if fuel != "Все":
        cars = cars[cars["fuel"] == fuel]

    prices = cars["selling_price"]
    count, price, distance = st.columns(3)
    count.metric("Автомобили", number(len(cars)))
    price.metric("Медианная цена", f"{number(prices.median())} ₹")
    distance.metric("Медианный пробег", f"{number(cars['km_driven'].median())} км")

    st.subheader("Распределение цен")
    full_range = st.checkbox("Показать весь диапазон цен")
    visible = prices if full_range else prices[prices <= prices.quantile(0.95)]
    if not full_range:
        st.caption(
            f"Цены до 95-го процентиля включительно. На гистограмме "
            f"{number(len(visible))} из {number(len(cars))} автомобилей."
        )
    st.altair_chart(price_histogram(visible), width="stretch")

    st.subheader("Цена по году выпуска")
    st.caption(
        "Точка показывает медиану, отрезок охватывает средние 50 % цен за год. "
        "При наведении видно число автомобилей."
    )
    st.altair_chart(price_by_year(cars), width="stretch")
