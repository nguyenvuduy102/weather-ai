import pandas as  pd
import requests
import os


URL = "https://archive-api.open-meteo.com/v1/archive"

# LATITUDE = 10.8231
# LONGITUDE = 106.6297
LATITUDE = 10.7540
LONGITUDE = 106.6634

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m"
]



def fetch_weather_data(year):
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": ",".join(VARIABLES),
        "timezone": "Asia/Ho_Chi_Minh",
        "models": "era5_land"
    }

    response = requests.get(
        URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data["hourly"])

    return df

def main():
    datasets = []

    for year in range(2021, 2026):
        print(f"Downloading data for {year}...")

        df = fetch_weather_data(year)

        datasets.append(df)

        print(f"Downloaded {len(df)} records")

    # Gộp dữ liệu của 5 năm
    weather_data = pd.concat(
        datasets,
        ignore_index=True
    )

    # Chuyển đổi kiểu dữ liệu thời gian
    weather_data["time"] = pd.to_datetime(
        weather_data["time"]
    )

    # Sắp xếp theo thời gian
    weather_data = weather_data.sort_values("time")

    # Tạo thư mục lưu dữ liệu
    os.makedirs("data", exist_ok=True)

    # Xuất file CSV
    weather_data.to_csv(
        "data/weather_data_quan5.csv",
        index=False
    )

    print("\nDownload completed!")
    print(f"Total records: {len(weather_data)}")
    print(weather_data.head())


if __name__ == "__main__":
    main()

