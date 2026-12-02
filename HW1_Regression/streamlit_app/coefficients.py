import altair as alt
import pandas as pd
import streamlit as st


GROUPS = {
    "pipeline-1": "Числовые признаки",
    "pipeline-2": "Числовые признаки",
    "pipeline-3": "Категории",
    "countvectorizer-1": "Марки",
    "countvectorizer-2": "Модели автомобилей",
}

LABELS = {
    "km_driven": "Пробег",
    "mileage": "Топливная экономичность",
    "engine": "Объём двигателя",
    "torque": "Крутящий момент",
    "max_torque_rpm": "Обороты при максимальном моменте",
    "year": "Год выпуска",
    "max_power": "Мощность",
    "year^2": "Год выпуска²",
    "year max_power": "Год выпуска × мощность",
    "max_power^2": "Мощность²",
}

CATEGORY_LABELS = {
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "transmission": "Коробка",
    "owner": "Владелец",
    "seats": "Число мест",
}


def coefficient_table(model):
    rows = []
    names = model[0].get_feature_names_out()
    for name, value in zip(names, model[-1].coef_, strict=True):
        source, feature = name.split("__", 1)
        label = LABELS.get(feature, feature)
        if source == "pipeline-3":
            column, category = feature.rsplit("_", 1)
            label = f"{CATEGORY_LABELS[column]} · {category}"
        rows.append((label, GROUPS[source], value))

    table = pd.DataFrame(rows, columns=["Признак", "Группа", "Коэффициент"])
    return table.sort_values("Коэффициент", key=abs, ascending=False)


def render_coefficients(model):
    st.header("Коэффициенты модели")
    table = coefficient_table(model)
    groups = sorted(table["Группа"].unique())
    group = st.selectbox("Группа признаков", ["Все признаки", *groups])
    if group != "Все признаки":
        table = table[table["Группа"] == group]

    top = table.head(12).copy()
    top["Тысяч рупий"] = top["Коэффициент"] / 1000
    st.caption(f"Показано {len(top)} из {len(table)} коэффициентов в порядке убывания абсолютной величины.")
    bars = alt.Chart(top).mark_bar().encode(
        x=alt.X("Тысяч рупий:Q", title="Коэффициент, тыс. ₹"),
        y=alt.Y("Признак:N", sort=top["Признак"].tolist(), title=None, axis=alt.Axis(labelLimit=230)),
        color=alt.condition(alt.datum["Коэффициент"] >= 0, alt.value("#19715B"), alt.value("#B15236")),
        tooltip=["Признак:N", "Группа:N", alt.Tooltip("Коэффициент:Q", title="Вес, ₹", format=",.0f")],
    )
    zero = alt.Chart(pd.DataFrame({"Ноль": [0]})).mark_rule(color="#65746D").encode(x="Ноль:Q")
    st.altair_chart((bars + zero).properties(height=34 * len(top)), width="stretch")
    st.caption(
        "Знак задаёт направление вклада в прогноз. Числовые признаки стандартизированы, "
        "квадраты и произведение вычислены после стандартизации. Для категорий вес — разница "
        "с базовым уровнем при тех же остальных признаках. Базовый автомобиль работает на газе CNG, "
        "продаётся дилером, имеет автоматическую коробку, первого владельца и два места. "
        "Веса марки и модели складываются."
    )
    with st.expander("Таблица коэффициентов выбранной группы"):
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={"Коэффициент": st.column_config.NumberColumn("Коэффициент, ₹", format="%.0f")},
        )
