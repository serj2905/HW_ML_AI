import pickle
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[1] / "solutions" / "model.pickle"
FEATURES = (
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
)
NUMBER_UNITS = {"mileage": r"(?:kmpl|km/kg)", "engine": "cc", "max_power": "bhp"}
TORQUE_PATTERN = (
    r"^(?P<moment>\d+(?:\.\d+)?)\s*(?:nm|kgm)?"
    r"(?:\s*\(\s*\d+(?:\.\d+)?\s*(?:kgm)?\s*\))?"
    r"(?:\s*(?:@|at|/)\s*(?P<start>\d+)"
    r"(?:\s*(?P<separator>\+/-|[-~])\s*(?P<end>\d+))?"
    r"\s*(?:rpm|\(\s*(?:kgm|nm)\s*@\s*rpm\s*\))?)?$"
)


def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def check_rows(invalid, column):
    indices = np.flatnonzero(invalid.fillna(False))
    if indices.size:
        rows = ", ".join(str(index + 1) for index in indices[:5])
        raise ValueError(f"Проверьте значения «{column}» в строках данных {rows}.")


def numeric_feature(values, column):
    values = values.astype("string").str.strip().str.lower().replace("", pd.NA)
    if column in NUMBER_UNITS:
        values = values.str.replace(rf"\s*{NUMBER_UNITS[column]}$", "", regex=True)
    number = pd.to_numeric(values, errors="coerce").astype(float)
    invalid = values.notna() & values.ne("") & (~np.isfinite(number) | number.lt(0))
    if column in {"year", "seats"}:
        invalid |= number.notna() & (number.lt(1) | number.mod(1).ne(0))
    check_rows(invalid, column)
    return number


def prepare_features(frame):
    missing = [column for column in FEATURES if column not in frame]
    if missing:
        raise ValueError("Добавьте столбцы " + ", ".join(missing) + ".")
    if frame.empty:
        raise ValueError("Добавьте хотя бы одну строку с признаками автомобиля.")
    features = frame.loc[:, list(FEATURES)].copy()
    for column in ("name", "fuel", "seller_type", "transmission", "owner"):
        values = features[column].astype("string").str.strip().replace("", pd.NA)
        features[column] = values.to_numpy(dtype=object, na_value=np.nan)
    check_rows(features["name"].isna(), "name")
    for column in ("year", "km_driven", "mileage", "engine", "max_power", "seats"):
        features[column] = numeric_feature(features[column], column)

    torque = features["torque"].astype("string").str.lower().str.strip().replace("", pd.NA)
    torque = torque.str.replace(r"(?<=\d),(?=\d{3}(?!\d))", "", regex=True)
    parts = torque.str.extract(TORQUE_PATTERN)
    moment = parts["moment"].astype(float)
    check_rows(torque.notna() & ~np.isfinite(moment), "torque")
    unit = torque.str.extract(r"(nm|kgm)", expand=False)
    features["torque"] = moment.mask(unit.eq("kgm").fillna(False), moment * 9.80665)
    start = parts["start"].astype(float)
    end = parts["end"].astype(float)
    rpm = end.fillna(start).mask(parts["separator"].eq("+/-").fillna(False), start + end)
    if "max_torque_rpm" in frame:
        rpm = numeric_feature(frame["max_torque_rpm"], "max_torque_rpm").fillna(rpm)
    features["max_torque_rpm"] = rpm
    return features


def predict(model, frame):
    return model.predict(prepare_features(frame))
