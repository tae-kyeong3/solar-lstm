# ============================================
# 특정 시간대 재생에너지 발전량 예측
# 예측 대상 : 2023-07-16 12:00
# (직전 24시간 데이터를 이용한 다음 시간 예측)
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import random

SEED = 42

np.random.seed(SEED)

tf.random.set_seed(SEED)

random.seed(SEED)

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


# ============================================
# 1. 파일 경로
# ============================================

SOLAR_CSV = r"C:\Users\pju09\OneDrive\바탕 화면\lstm\태양광 최종\yeongam_pv_lstm_dataset_one_generator_2023.csv"

WIND_CSV = r"C:\Users\pju09\OneDrive\바탕 화면\lstm\풍력 최종\yeonggwang_wind_pv_lstm_dataset_2023.csv"


# ============================================
# 2. 예측 시간 설정
# ============================================

TARGET_TIME = "2023-07-16 10:00:00"

SEQ_LEN = 24


# ============================================
# 3. 공통 함수
# ============================================

def build_model(seq_len, feature_count):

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


def make_sequence(data, seq_len, target_index):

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


def inverse_transform(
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
# 4. 태양광 예측
# ============================================

solar_df = pd.read_csv(
    SOLAR_CSV,
    encoding="utf-8-sig"
)

solar_df.columns = solar_df.columns.str.strip()

solar_df = solar_df.rename(columns={

    "癤풼atetime": "datetime",
    "datetime": "datetime",

    "temperature_C": "temperature",

    "humidity_percent": "humidity",

    "irradiance": "irradiance",

    "power_kWh": "power_kWh"
})

solar_df["datetime"] = pd.to_datetime(
    solar_df["datetime"]
)

solar_df = solar_df.sort_values(
    "datetime"
).reset_index(drop=True)

solar_features = [
    "temperature",
    "humidity",
    "irradiance",
    "power_kWh"
]

solar_target = "power_kWh"

solar_target_index = solar_features.index(
    solar_target
)

solar_data = solar_df[solar_features].values

solar_scaler = MinMaxScaler()

solar_scaled = solar_scaler.fit_transform(
    solar_data
)

X_solar, y_solar = make_sequence(
    solar_scaled,
    SEQ_LEN,
    solar_target_index
)

solar_model = build_model(
    SEQ_LEN,
    len(solar_features)
)

solar_model.fit(
    X_solar,
    y_solar,
    epochs=20,
    batch_size=32,
    verbose=1
)

target_dt = pd.to_datetime(TARGET_TIME)

target_index = solar_df.index[
    solar_df["datetime"] == target_dt
][0]

input_start = target_index - SEQ_LEN

input_end = target_index

solar_input = solar_scaled[
    input_start:input_end
]

solar_input = solar_input.reshape(
    1,
    SEQ_LEN,
    len(solar_features)
)

solar_pred_scaled = solar_model.predict(
    solar_input
)

solar_pred = inverse_transform(
    solar_pred_scaled,
    solar_scaler,
    len(solar_features),
    solar_target_index
)[0]

solar_real = solar_df.loc[
    target_index,
    "power_kWh"
]

# 야간 보정
if target_dt.hour < 6 or target_dt.hour >= 18:
    solar_pred = 0.0

solar_error = abs(
    solar_real - solar_pred
)

solar_error_rate = (
    solar_error / solar_real
) * 100


# ============================================
# 5. 풍력 예측
# ============================================

wind_df = pd.read_csv(
    WIND_CSV,
    encoding="cp949"
)

wind_df.columns = wind_df.columns.str.strip()

wind_df = wind_df.rename(columns={

    "일시": "datetime",

    "기온(°C)": "temperature",

    "풍속(m/s)": "wind_speed",

    "풍향(16방위)": "wind_direction",

    "습도(%)": "humidity",

    "현지기압(hPa)": "pressure"
})

wind_df["datetime"] = pd.to_datetime(
    wind_df["datetime"]
)

wind_df = wind_df.sort_values(
    "datetime"
).reset_index(drop=True)

# 풍향 각도 변환
wind_df["wind_degree"] = (
    wind_df["wind_direction"] * 22.5
)

wind_rad = np.deg2rad(
    wind_df["wind_degree"]
)

wind_df["wind_dir_sin"] = np.sin(
    wind_rad
)

wind_df["wind_dir_cos"] = np.cos(
    wind_rad
)

# 공기밀도 계산
temperature_K = (
    wind_df["temperature"] + 273.15
)

pressure_Pa = (
    wind_df["pressure"] * 100
)

R = 287.05

wind_df["air_density"] = (
    pressure_Pa /
    (R * temperature_K)
)

STANDARD_DENSITY = 1.225

wind_df["density_ratio"] = (
    wind_df["air_density"] /
    STANDARD_DENSITY
)

# 풍력 발전량 생성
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


wind_df["power_kWh"] = wind_df.apply(
    lambda row: calculate_power(
        row["wind_speed"],
        row["density_ratio"]
    ),
    axis=1
)

wind_features = [
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
    "temperature",
    "humidity",
    "pressure",
    "power_kWh"
]

wind_target = "power_kWh"

wind_target_index = wind_features.index(
    wind_target
)

wind_data = wind_df[wind_features].values

wind_scaler = MinMaxScaler()

wind_scaled = wind_scaler.fit_transform(
    wind_data
)

X_wind, y_wind = make_sequence(
    wind_scaled,
    SEQ_LEN,
    wind_target_index
)

wind_model = build_model(
    SEQ_LEN,
    len(wind_features)
)

wind_model.fit(
    X_wind,
    y_wind,
    epochs=20,
    batch_size=32,
    verbose=1
)

wind_target_index_df = wind_df.index[
    wind_df["datetime"] == target_dt
][0]

wind_input = wind_scaled[
    wind_target_index_df - SEQ_LEN:
    wind_target_index_df
]

wind_input = wind_input.reshape(
    1,
    SEQ_LEN,
    len(wind_features)
)

wind_pred_scaled = wind_model.predict(
    wind_input
)

wind_pred = inverse_transform(
    wind_pred_scaled,
    wind_scaler,
    len(wind_features),
    wind_target_index
)[0]

wind_real = wind_df.loc[
    wind_target_index_df,
    "power_kWh"
]

wind_error = abs(
    wind_real - wind_pred
)

if wind_real == 0:
    wind_error_rate = None
else:
    wind_error_rate = (wind_error / wind_real) * 100

# ============================================
# 6. 통합 결과 출력
# ============================================

total_real = solar_real + wind_real

total_pred = solar_pred + wind_pred

total_error = abs(
    total_real - total_pred
)

if total_real == 0:
    total_error_rate = None
else:
    total_error_rate = (total_error / total_real) * 100


print("\n================================")
print("특정 시간대 재생에너지 발전량 예측 결과")
print("================================")

print(f"\n예측 대상 시간 : {TARGET_TIME}")

print("\n===== 태양광 =====")

print(f"예측 발전량 : {solar_pred:.4f} kWh")

print(f"실제 발전량 : {solar_real:.4f} kWh")

print(f"오차 : {solar_error:.4f} kWh")

print(f"오차율 : {solar_error_rate:.2f} %")

print("\n===== 풍력 =====")

print(f"예측 발전량 : {wind_pred:.4f} kWh")

print(f"실제 발전량 : {wind_real:.4f} kWh")

print(f"오차 : {wind_error:.4f} kWh")

if wind_error_rate is None:
    print("오차율 : 계산 불가 (실제 발전량이 0 kWh)")
else:
    print(f"오차율 : {wind_error_rate:.2f} %")

print("\n===== 통합 재생에너지 =====")

print(f"예측 발전량 : {total_pred:.4f} kWh")

print(f"실제 발전량 : {total_real:.4f} kWh")

print(f"오차 : {total_error:.4f} kWh")

print(f"오차율 : {total_error_rate:.2f} %")


# ============================================
# 7. 결과 CSV 저장
# ============================================

result_df = pd.DataFrame({

    "datetime": [TARGET_TIME],

    "solar_pred_kWh": [solar_pred],

    "solar_real_kWh": [solar_real],

    "solar_error_percent": [solar_error_rate],

    "wind_pred_kWh": [wind_pred],

    "wind_real_kWh": [wind_real],

    "wind_error_percent": [wind_error_rate],

    "total_pred_kWh": [total_pred],

    "total_real_kWh": [total_real],

    "total_error_percent": [total_error_rate]
})

SAVE_PATH = (
    r"C:\Users\pju09\OneDrive\바탕 화면\lstm\specific_time_prediction_result.csv"
)

result_df.to_csv(
    SAVE_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nCSV 저장 완료")
print(SAVE_PATH)