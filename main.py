
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model


app = FastAPI(title="Temperature Prediction API")


# =========================
# 1. CONFIGURATION
# =========================

VN_TZ = timezone(timedelta(hours=7))
TIMEZONE = "Asia/Ho_Chi_Minh"

# Tọa độ Quận 5
LATITUDE = 10.7540
LONGITUDE = 106.6634

LOOKBACK = 12
HORIZON = 3

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
]

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# =========================
# 2. LOAD MODEL AND SCALERS
# =========================

model = load_model(
    MODEL_DIR / "best_lstm_12h_6f.keras",
    compile=False
)

scaler_X = joblib.load(
    MODEL_DIR / "scaler_X_12h_6f.pkl"
)

scaler_y = joblib.load(
    MODEL_DIR / "scaler_y_12h_6f.pkl"
)


# =========================
# 3. REQUEST SCHEMA
# =========================

class SensorData(BaseModel):
    measured_at: datetime
    air_temperature: Optional[float] = None
    air_humidity: Optional[float] = None


class SensorRequest(BaseModel):
    success: bool = True
    timezone: str = TIMEZONE
    total: int
    data: List[SensorData]


# =========================
# 4. TIMEZONE
# =========================

def to_vietnam_time(dt: datetime):

    if dt.tzinfo is None:
        return dt.replace(tzinfo=VN_TZ)

    return dt.astimezone(VN_TZ)


# =========================
# 5. WEATHER API
# =========================

def fetch_weather_data(
    start_time: datetime,
    end_time: datetime
):

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_time.strftime("%Y-%m-%d"),
        "end_date": end_time.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": TIMEZONE
    }

    now = datetime.now(VN_TZ)

    # Dữ liệu cũ sử dụng Historical API
    if end_time < now - timedelta(days=7):

        url = ARCHIVE_URL
        params["models"] = "era5_land"

    else:

        url = FORECAST_URL

    try:

        response = requests.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        hourly = response.json()["hourly"]

        df = pd.DataFrame({
            "time": pd.to_datetime(hourly["time"]),
            "temperature_2m": hourly["temperature_2m"],
            "relative_humidity_2m": hourly[
                "relative_humidity_2m"
            ]
        })

        df = df.set_index("time").sort_index()

        return df

    except (requests.RequestException, KeyError, ValueError):

        raise HTTPException(
            status_code=502,
            detail="Không thể lấy dữ liệu từ Open-Meteo"
        )


# =========================
# 6. GET WEATHER BY TIME
# =========================

def get_weather_at_time(
    weather_df,
    measured_at
):

    timestamp = pd.Timestamp(
        measured_at.replace(tzinfo=None)
    ).floor("h")

    if timestamp not in weather_df.index:

        raise HTTPException(
            status_code=502,
            detail=f"Không có dữ liệu thời tiết tại {timestamp}"
        )

    weather = weather_df.loc[timestamp]

    return (
        weather["temperature_2m"],
        weather["relative_humidity_2m"]
    )


# =========================
# 7. FEATURE ENGINEERING
# =========================

def create_features(
    measured_at,
    temperature,
    humidity
):

    hour = measured_at.hour
    month = measured_at.month

    hour_sin = np.sin(
        2 * np.pi * hour / 24
    )

    hour_cos = np.cos(
        2 * np.pi * hour / 24
    )

    month_sin = np.sin(
        2 * np.pi * (month - 1) / 12
    )

    month_cos = np.cos(
        2 * np.pi * (month - 1) / 12
    )

    return [
        temperature,
        humidity,
        hour_sin,
        hour_cos,
        month_sin,
        month_cos
    ]


# =========================
# 8. MODEL PREDICTION
# =========================

def predict_temperature(input_features):

    # Shape: (12, 6)
    X = pd.DataFrame(
        input_features,
        columns=FEATURES
    )

    if not np.isfinite(X.to_numpy()).all():

        raise HTTPException(
            status_code=422,
            detail="Dữ liệu đầu vào không hợp lệ"
        )

    # Chuẩn hóa bằng scaler đã train
    X_scaled = scaler_X.transform(X)

    # Shape: (1, 12, 6)
    X_scaled = X_scaled.reshape(
        1,
        LOOKBACK,
        len(FEATURES)
    ).astype(np.float32)

    # Dự đoán 3 giờ tương lai
    prediction = model.predict(
        X_scaled,
        verbose=0
    )

    # Chuyển kết quả về độ C
    prediction = scaler_y.inverse_transform(
        prediction.reshape(-1, 1)
    ).flatten()

    if not np.isfinite(prediction).all():

        raise HTTPException(
            status_code=500,
            detail="Model trả về kết quả không hợp lệ"
        )

    return prediction


# =========================
# 9. HEALTH CHECK
# =========================

@app.get("/")
def health_check():

    return {
        "success": True,
        "message": "API is running"
    }


# =========================
# 10. PREDICT ENDPOINT
# =========================

@app.post("/predict")
def predict(request: SensorRequest):

    # Kiểm tra số lượng bản ghi
    if len(request.data) != LOOKBACK:

        raise HTTPException(
            status_code=400,
            detail="Yêu cầu đúng 12 mốc dữ liệu"
        )

    if request.total != len(request.data):

        raise HTTPException(
            status_code=400,
            detail="total không khớp số lượng dữ liệu"
        )

    # Chuẩn hóa dữ liệu client
    rows = [
        {
            "measured_at": to_vietnam_time(
                row.measured_at
            ),
            "air_temperature": row.air_temperature,
            "air_humidity": row.air_humidity
        }

        for row in request.data
    ]

    # Sắp xếp thời gian tăng dần
    rows.sort(
        key=lambda row: row["measured_at"]
    )

    # Kiểm tra các mốc cách nhau đúng 1 giờ
    for i in range(1, len(rows)):

        difference = (
            rows[i]["measured_at"]
            - rows[i - 1]["measured_at"]
        )

        if difference != timedelta(hours=1):

            raise HTTPException(
                status_code=400,
                detail="Các mốc dữ liệu phải cách nhau đúng 1 giờ"
            )

    start_time = rows[0]["measured_at"]
    last_time = rows[-1]["measured_at"]

    if last_time > datetime.now(VN_TZ):

        raise HTTPException(
            status_code=400,
            detail="Dữ liệu lịch sử không được nằm trong tương lai"
        )

    # Kiểm tra dữ liệu cảm biến
    for row in rows:

        temperature = row["air_temperature"]
        humidity = row["air_humidity"]

        if temperature is not None:

            if not np.isfinite(temperature):

                raise HTTPException(
                    status_code=422,
                    detail="Nhiệt độ không hợp lệ"
                )

        if humidity is not None:

            if not np.isfinite(humidity) or not 0 <= humidity <= 100:

                raise HTTPException(
                    status_code=422,
                    detail="Độ ẩm phải nằm trong khoảng 0-100%"
                )

    # Kiểm tra có dữ liệu bị thiếu hay không
    need_weather_api = any(
        row["air_temperature"] is None
        or row["air_humidity"] is None
        for row in rows
    )

    weather_df = None

    # Chỉ gọi Weather API khi cần
    if need_weather_api:

        weather_df = fetch_weather_data(
            start_time,
            last_time
        )

    history = []
    input_features = []

    # Xử lý 12 mốc dữ liệu
    for row in rows:

        measured_at = row["measured_at"]
        temperature = row["air_temperature"]
        humidity = row["air_humidity"]

        # Nếu thiếu nhiệt độ hoặc độ ẩm
        if temperature is None or humidity is None:

            api_temperature, api_humidity = get_weather_at_time(
                weather_df,
                measured_at
            )

            # Chỉ thay thế nhiệt độ bị null
            if temperature is None:

                temperature = api_temperature

            # Chỉ thay thế độ ẩm bị null
            if humidity is None:

                humidity = api_humidity

        # Kiểm tra dữ liệu sau khi bổ sung
        if pd.isna(temperature) or pd.isna(humidity):

            raise HTTPException(
                status_code=502,
                detail=f"Thiếu dữ liệu thời tiết tại {measured_at}"
            )

        temperature = float(temperature)
        humidity = float(humidity)

        if (
            not np.isfinite(temperature)
            or not np.isfinite(humidity)
            or not 0 <= humidity <= 100
        ):

            raise HTTPException(
                status_code=502,
                detail=f"Dữ liệu thời tiết không hợp lệ tại {measured_at}"
            )

        # Lưu lịch sử
        history.append({
            "measured_at": measured_at.isoformat(
                timespec="seconds"
            ),
            "air_temperature": temperature,
            "air_humidity": humidity
        })

        # Tạo 6 features giống lúc training
        features = create_features(
            measured_at,
            temperature,
            humidity
        )

        input_features.append(features)

    # Dự đoán bằng LSTM
    predictions = predict_temperature(
        input_features
    )

    forecast = []

    for i in range(HORIZON):

        next_time = last_time + timedelta(
            hours=i + 1
        )

        forecast.append({
            "measured_at": next_time.isoformat(
                timespec="seconds"
            ),
            "air_temperature": round(
                float(predictions[i]),
                2
            )
        })

    return {
        "success": True,
        "timezone": TIMEZONE,
        "history_count": len(history),
        "forecast_count": len(forecast),
        "history": history,
        "forecast": forecast
    }
