from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from coefficients import render_coefficients
from eda import FUELS, number, render_eda
from inference import load_model, predict


EXAMPLE = Path(__file__).parent / "data" / "example.csv"
SELLER = {"Individual": "Частное лицо", "Dealer": "Дилер", "Trustmark Dealer": "Сертифицированный дилер"}
GEARBOX = {"Manual": "Механическая", "Automatic": "Автоматическая"}
OWNER = {
    "First Owner": "Первый", "Second Owner": "Второй", "Third Owner": "Третий",
    "Fourth & Above Owner": "Четвёртый или следующий", "Test Drive Car": "Автомобиль для тест-драйва",
}


def single_car(model):
    fields, result = st.columns([1.7, 1], gap="large")
    with fields:
        name = st.text_input(
            "Марка, модель и комплектация", "Mahindra Xylo E4 BS IV",
            help="Введите название латиницей, как в объявлении.",
        )
        left, right = st.columns(2)
        year = left.number_input("Год выпуска", 1886, date.today().year, 2010)
        distance = right.number_input("Пробег, км", min_value=0, value=168000, step=1000)
        fuel = left.selectbox("Топливо", FUELS, format_func=FUELS.get)
        gearbox = right.selectbox("Коробка передач", GEARBOX, format_func=GEARBOX.get)
        with st.expander("Двигатель и история автомобиля"):
            left, right = st.columns(2)
            engine = left.number_input("Объём двигателя, см³", min_value=1, value=2498)
            power = right.number_input("Мощность, bhp", min_value=0.1, value=112.0)
            torque = left.number_input("Крутящий момент, Н·м", min_value=0.0, value=260.0)
            rpm = right.number_input("Обороты при максимальном моменте, об/мин", min_value=0, value=2200)
            unit = "км/кг" if fuel in ("CNG", "LPG") else "км/л"
            mileage = left.number_input(f"Топливная экономичность, {unit}", min_value=0.0, value=14.0)
            seats = right.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=4)
            seller = left.selectbox("Продавец", SELLER, format_func=SELLER.get)
            owner = right.selectbox("Владелец по счёту", OWNER, format_func=OWNER.get)
    car = dict(
        name=name, year=year, km_driven=distance, fuel=fuel, transmission=gearbox,
        engine=engine, max_power=power, mileage=mileage, torque=torque,
        max_torque_rpm=rpm, seats=seats, seller_type=seller, owner=owner,
    )
    with result.container(border=True):
        if not name.strip():
            st.info("Введите марку и модель, чтобы получить прогноз.")
            return
        price = predict(model, pd.DataFrame([car]))[0]
        st.metric("Прогноз цены", f"{number(price)} ₹")
        st.text(f"{name.strip()} · {year}")
        if price <= 0:
            st.warning("Модель дала неположительную оценку. Использовать её как цену продажи нельзя.")
        if year < 1983 or year > 2020:
            st.warning("Год выпуска за пределами обучающей выборки (1983–2020).")
        st.divider()
        st.caption("На тестовой выборке 393 из 1 000 прогнозов отличались от цены продажи не более чем на 10 %.")


def batch_prediction(model):
    st.write("Загрузите CSV со столбцами из примера. Каждая строка — один автомобиль.")
    st.download_button("Скачать пример CSV", EXAMPLE.read_bytes(), "cars_example.csv", "text/csv")
    upload = st.file_uploader("Файл CSV в UTF-8", type="csv", help="Разделитель — запятая или точка с запятой.")
    if upload is None:
        return
    try:
        header = upload.readline()
        upload.seek(0)
        delimiter = ";" if header.count(b";") > header.count(b",") else ","
        cars = pd.read_csv(upload, sep=delimiter, encoding="utf-8-sig")
        prices = predict(model, cars)
    except UnicodeDecodeError:
        st.error("Сохраните файл в кодировке UTF-8 и загрузите его ещё раз.")
        return
    except pd.errors.EmptyDataError:
        st.error("Файл пуст. Добавьте заголовки и хотя бы один автомобиль.")
        return
    except pd.errors.ParserError:
        st.error("Не удалось прочитать CSV. Проверьте разделители и число полей в строках.")
        return
    except ValueError as error:
        st.error(str(error))
        return
    predictions = cars.assign(predicted_price_inr=prices.round(2))
    st.subheader("Результаты прогноза")
    st.caption(f"Обработано автомобилей — {number(len(cars))}. Порядок строк сохранён.")
    if (prices <= 0).any():
        st.warning(f"Неположительных оценок — {(prices <= 0).sum()}. Эти оценки непригодны как цены продажи.")
    st.dataframe(
        predictions[["name", "year", "predicted_price_inr"]],
        hide_index=True, width="stretch",
        column_config={"name": "Автомобиль", "year": "Год", "predicted_price_inr": "Прогноз, ₹"},
    )
    st.download_button(
        "Скачать прогнозы", predictions.to_csv(index=False).encode("utf-8-sig"),
        "car_predictions.csv", "text/csv", type="primary",
    )


def main():
    st.set_page_config(page_title="Цены на автомобили", page_icon="🚘", layout="wide")
    st.title("Цены на автомобили")
    st.write("Оценка подержанных автомобилей на индийском рынке. Цены указаны в рупиях (₹).")
    model = st.cache_resource(load_model)()
    forecast, data, weights = st.tabs(["Прогноз цены", "Обзор данных", "Коэффициенты"])
    with forecast:
        mode = st.radio("Источник данных", ["Один автомобиль", "CSV-файл"], horizontal=True)
        if mode == "Один автомобиль":
            single_car(model)
        else:
            batch_prediction(model)
    with data:
        render_eda()
    with weights:
        render_coefficients(model)


if __name__ == "__main__":
    main()
