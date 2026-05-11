# ============================================
# 태양광 + 풍력 다음 시간대 발전량 예측
# LSTM 기반 통합 재생에너지 예측 알고리즘
# 시드 고정 버전
# ============================================

import numpy as np
import pandas as pd
import random
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ============================================
# 1. 시드 고정
# ============================================

SEED = 42

np.random.seed(SEED)

tf.random.set_seed(SEED)

random.seed(SEED)


# ============================================
# 2. 파일 경로
# ============================================

SOLAR_CSV = r"C:\Users\pju09\OneDrive\바탕 화면\lstm\태양광 최종\yeongam_pv_lstm_dataset_one_generator_2023.csv"

WIND_CSV = r"C:\Users\pju09\OneDrive\바탕 화면\lstm\풍력 최종\yeonggwang_wind_pv_lstm_dataset_2023.csv"


# ============================================
# 3. 설정값
# ============================================

SEQ_LEN = 24


# ============================================
# 4. 공통 함수
# ============================================

def build_lstm_model(seq_len, feature_count):

    model = Sequential()

    model.add(
        LSTM(
            64,
            return_sequences=True,
            input_shape=(seq_len, feature_count)
        )
    )

    model.add(Dropout(0.2))

    model.add(LSTM(32))

    model.add(Dropout(0.2))

    model.add(Dense(16, activation="relu"))

    model.add(Dense(1))

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


def make_sequences(data, seq_len, target_index):

    X = []
    y = []

    for i in range(len(data) - seq_len):

        X.append(
            data[i:i + seq_len]
        )

        y.append(
            data[i + seq_len, target_index]
        )

    return np.array(X), np.array(y)


def inverse_transform_target(
    values,
    scaler,
    feature_count,
    target_index
):

    dummy = np.zeros(
        (len(values), feature_count)
    )

    dummy[:, target_index] = values.reshape(-1)

    restored = scaler.inverse_transform(dummy)

    return restored[:, target_index]


# ============================================
# 5. 태양광 발전량 예측
# ============================================

def solar_lstm_forecast():

    df = pd.read_csv(
        SOLAR_CSV,
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

    df = df.rename(columns={

        "癤풼atetime": "datetime",

        "datetime": "datetime",

        "temperature_C": "temperature",

        "humidity_percent": "humidity",

        "irradiance": "irradiance",

        "power_kWh": "power_kWh"
    })

    df["datetime"] = pd.to_datetime(
        df["datetime"]
    )

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    df = df[[
        "datetime",
        "temperature",
        "humidity",
        "irradiance",
        "power_kWh"
    ]]

    df = df.interpolate()

    df = df.dropna().reset_index(drop=True)

    features = [
        "temperature",
        "humidity",
        "irradiance",
        "power_kWh"
    ]

    target = "power_kWh"

    target_index = features.index(target)

    data = df[features].values

    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(data)

    X, y = make_sequences(
        scaled_data,
        SEQ_LEN,
        target_index
    )

    train_size = int(len(X) * 0.8)

    X_train = X[:train_size]
    y_train = y[:train_size]

    X_test = X[train_size:]
    y_test = y[train_size:]

    model = build_lstm_model(
        SEQ_LEN,
        len(features)
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    pred_scaled = model.predict(X_test)

    y_test_real = inverse_transform_target(
        y_test,
        scaler,
        len(features),
        target_index
    )

    y_pred_real = inverse_transform_target(
        pred_scaled,
        scaler,
        len(features),
        target_index
    )

    mae = mean_absolute_error(
        y_test_real,
        y_pred_real
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_real,
            y_pred_real
        )
    )

    # ============================================
    # 다음 시간 발전량 예측
    # ============================================

    last_input = scaled_data[-SEQ_LEN:]

    last_input = last_input.reshape(
        1,
        SEQ_LEN,
        len(features)
    )

    next_pred_scaled = model.predict(
        last_input
    )

    next_power = inverse_transform_target(
        next_pred_scaled,
        scaler,
        len(features),
        target_index
    )[0]

    last_time = df["datetime"].iloc[-1]

    next_time = (
        last_time +
        pd.Timedelta(hours=1)
    )

    # 야간 태양광 보정
    if next_time.hour < 6 or next_time.hour >= 18:
        next_power = 0.0

    return {
        "next_time": next_time,
        "next_power": next_power,
        "mae": mae,
        "rmse": rmse
    }


# ============================================
# 6. 풍력 발전량 예측
# ============================================

def wind_lstm_forecast():

    df = pd.read_csv(
        WIND_CSV,
        encoding="cp949"
    )

    df.columns = df.columns.str.strip()

    df = df.rename(columns={

        "일시": "datetime",

        "기온(°C)": "temperature",

        "풍속(m/s)": "wind_speed",

        "풍향(16방위)": "wind_direction",

        "습도(%)": "humidity",

        "현지기압(hPa)": "pressure"
    })

    df["datetime"] = pd.to_datetime(
        df["datetime"]
    )

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    df = df[[
        "datetime",
        "temperature",
        "wind_speed",
        "wind_direction",
        "humidity",
        "pressure"
    ]]

    df = df.interpolate()

    df = df.dropna().reset_index(drop=True)

    # 풍향 → 각도 변환
    df["wind_degree"] = (
        df["wind_direction"] * 22.5
    )

    wind_rad = np.deg2rad(
        df["wind_degree"]
    )

    df["wind_dir_sin"] = np.sin(wind_rad)

    df["wind_dir_cos"] = np.cos(wind_rad)

    # 공기밀도 계산
    temperature_K = (
        df["temperature"] + 273.15
    )

    pressure_Pa = (
        df["pressure"] * 100
    )

    R = 287.05

    df["air_density"] = (
        pressure_Pa /
        (R * temperature_K)
    )

    STANDARD_DENSITY = 1.225

    df["density_ratio"] = (
        df["air_density"] /
        STANDARD_DENSITY
    )

    # 풍력 발전량 계산
    RATED_POWER = 3000

    CUT_IN = 3.0

    RATED_SPEED = 12.0

    CUT_OUT = 25.0

    def calculate_power(v, density_ratio):

        if v < CUT_IN:
            return 0

        elif v >= CUT_OUT:
            return 0

        elif v < RATED_SPEED:

            power = (
                RATED_POWER *
                (
                    (v**3 - CUT_IN**3) /
                    (RATED_SPEED**3 - CUT_IN**3)
                )
            )

            return power * density_ratio

        else:
            return RATED_POWER * density_ratio

    df["power_kWh"] = df.apply(
        lambda row: calculate_power(
            row["wind_speed"],
            row["density_ratio"]
        ),
        axis=1
    )

    df["power_kWh"] = df["power_kWh"].clip(
        lower=0,
        upper=RATED_POWER
    )

    features = [
        "wind_speed",
        "wind_dir_sin",
        "wind_dir_cos",
        "temperature",
        "humidity",
        "pressure",
        "power_kWh"
    ]

    target = "power_kWh"

    target_index = features.index(target)

    data = df[features].values

    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(data)

    X, y = make_sequences(
        scaled_data,
        SEQ_LEN,
        target_index
    )

    train_size = int(len(X) * 0.8)

    X_train = X[:train_size]
    y_train = y[:train_size]

    X_test = X[train_size:]
    y_test = y[train_size:]

    model = build_lstm_model(
        SEQ_LEN,
        len(features)
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    pred_scaled = model.predict(X_test)

    y_test_real = inverse_transform_target(
        y_test,
        scaler,
        len(features),
        target_index
    )

    y_pred_real = inverse_transform_target(
        pred_scaled,
        scaler,
        len(features),
        target_index
    )

    mae = mean_absolute_error(
        y_test_real,
        y_pred_real
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_real,
            y_pred_real
        )
    )

    # ============================================
    # 다음 시간 풍력 발전량 예측
    # ============================================

    last_input = scaled_data[-SEQ_LEN:]

    last_input = last_input.reshape(
        1,
        SEQ_LEN,
        len(features)
    )

    next_pred_scaled = model.predict(
        last_input
    )

    next_power = inverse_transform_target(
        next_pred_scaled,
        scaler,
        len(features),
        target_index
    )[0]

    last_time = df["datetime"].iloc[-1]

    next_time = (
        last_time +
        pd.Timedelta(hours=1)
    )

    return {
        "next_time": next_time,
        "next_power": next_power,
        "mae": mae,
        "rmse": rmse
    }


# ============================================
# 7. 통합 실행
# ============================================

print("\n================================")
print("다음 시간 재생에너지 발전량 예측")
print("================================")

solar_result = solar_lstm_forecast()

wind_result = wind_lstm_forecast()

total_power = (
    solar_result["next_power"]
    + wind_result["next_power"]
)

print(f"\n예측 시간 : {solar_result['next_time']}")

print("\n===== 태양광 =====")

print(
    f"다음 시간 예측 발전량 : "
    f"{solar_result['next_power']:.4f} kWh"
)

print("\n===== 풍력 =====")

print(
    f"다음 시간 예측 발전량 : "
    f"{wind_result['next_power']:.4f} kWh"
)

print("\n===== 통합 재생에너지 =====")

print(
    f"다음 시간 총 예측 발전량 : "
    f"{total_power:.4f} kWh"
)

print("\n===== 태양광 모델 성능 =====")

print(
    f"MAE : "
    f"{solar_result['mae']:.4f} kWh"
)

print(
    f"RMSE : "
    f"{solar_result['rmse']:.4f} kWh"
)

print("\n===== 풍력 모델 성능 =====")

print(
    f"MAE : "
    f"{wind_result['mae']:.4f} kWh"
)

print(
    f"RMSE : "
    f"{wind_result['rmse']:.4f} kWh"
)