import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    "data/weather_data.csv",
    parse_dates=["time"]
)

# Sắp xếp theo thời gian
df = df.sort_values("time")

# Xóa bản ghi trùng thời gian
df = df.drop_duplicates(subset=["time"])

# Đặt thời gian làm index
df = df.set_index("time")

# Đảm bảo dữ liệu liên tục theo giờ
df = df.asfreq("h")

# Giữ lại nhiệt độ gốc để tạo target
temperature = df["temperature_2m"].copy()

# Xử lý dữ liệu thiếu
df = df.ffill(limit=3)

print(df.isnull().sum())
print(df.shape)

hour = df.index.hour
month = df.index.month

df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

df["month_sin"] = np.sin(
    2 * np.pi * (month - 1) / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * (month - 1) / 12
)

FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    # "dew_point_2m",
    # "precipitation",
    # "surface_pressure",
    # "cloud_cover",
    # "wind_speed_10m",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
]

TARGET = "temperature_2m"

print(df[FEATURES].head())


# chia dư lieuj  thành 3 top


train = df.loc[df.index < "2024-01-01"]

val = df.loc[
    (df.index >= "2024-01-01") &
    (df.index < "2025-01-01")
]

test = df.loc[df.index >= "2025-01-01"]

print("Train:", train.shape)
print("Validation:", val.shape)
print("Test:", test.shape)


#---------chuẩn hóa dữ lieu 
scaler_X = StandardScaler()
scaler_y = StandardScaler()

# Chỉ fit trên tập train
scaler_X.fit(train[FEATURES])

scaler_y.fit(
    temperature.loc[train.index]
    .to_numpy()
    .reshape(-1, 1)
)

# Chuẩn hóa toàn bộ dữ liệu
X_scaled = scaler_X.transform(df[FEATURES])

y_scaled = scaler_y.transform(
    temperature.to_numpy().reshape(-1, 1)
)

print("X shape:", X_scaled.shape)
print("y shape:", y_scaled.shape)


#----sliding window tao dữ liệu cho lstm 
# LOOKBACK = 24
# HORIZON = 3

LOOKBACK = 12
HORIZON = 3


def create_sequences(
    X_data,
    y_data,
    timestamps,
    lookback,
    horizon
):
    X = []
    y = []
    target_times = []

    for i in range(
        len(X_data) - lookback - horizon + 1
    ):
        start = i
        end = i + lookback

        input_sequence = X_data[start:end]

        target_sequence = y_data[
            end:end + horizon, 0
        ]

        # Bỏ qua cửa sổ chứa dữ liệu thiếu
        if not np.isfinite(input_sequence).all():
            continue

        if not np.isfinite(target_sequence).all():
            continue

        X.append(input_sequence)
        y.append(target_sequence)

        target_times.append(
            timestamps[end:end + horizon]
        )

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(target_times)
    )

X, y, target_times = create_sequences(
    X_scaled,
    y_scaled,
    df.index,
    LOOKBACK,
    HORIZON
)

print("X:", X.shape)
print("y:", y.shape)
#-----Chia các Sequence thành Train, Validation, Test

val_start = np.datetime64("2024-01-01")
test_start = np.datetime64("2025-01-01")

first_target = target_times[:, 0]
last_target = target_times[:, -1]

train_mask = last_target < val_start

val_mask = (
    (first_target >= val_start) &
    (last_target < test_start)
)

test_mask = first_target >= test_start

X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.savez_compressed(
    # "data/processed_data.npz",
    "data/processed_data_12h_6f.npz",

    X_train=X_train,
    y_train=y_train,

    X_val=X_val,
    y_val=y_val,

    X_test=X_test,
    y_test=y_test,

    features=np.array(FEATURES),
    lookback=LOOKBACK,
    horizon=HORIZON
)

joblib.dump(
    scaler_X,
    "models/scaler_X_12h_6f.pkl"
)

joblib.dump(
    scaler_y,
    "models/scaler_y_12h_6f.pkl"
)

print("Preprocessing completed!")