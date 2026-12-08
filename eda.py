import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf
df = pd.read_csv(
    "data/weather_data.csv",
    parse_dates=["time"]
)

FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m"
]


# print(df.head())
# print(df.shape)
# print(df.info())
# print(df.describe())

# Kiểm tra giá trị thiếu
print(df.isnull().sum())

# Kiểm tra dữ liệu trùng lặp
print(df.duplicated().sum())

# Kiểm tra thời gian trùng lặp
print(df["time"].duplicated().sum())

# plt.figure(figsize=(15, 5))

# plt.plot(
#     df["time"].iloc[:168],
#     df["temperature_2m"].iloc[:168]
# )

# plt.title("Temperature from 2021 to 2025")
# plt.xlabel("Time")
# plt.ylabel("Temperature (°C)")
# plt.show()

# tuong quan 

# plt.figure(figsize=(10, 8))

# correlation = df.select_dtypes(
#     include="number"
# ).corr()

# sns.heatmap(
#     correlation,
#     annot=True,
#     cmap="coolwarm",
#     fmt=".2f"
# )

# plt.title("Correlation Matrix")
# plt.tight_layout()
# plt.show()

# kiem tra doi xung 
train = df[
    df["time"] < "2024-01-01"
].copy()

train = train.drop_duplicates(subset=["time"])
train = train.set_index("time").asfreq("h")

# train = np.log1p(
#     train
# )
# train.hist(
#     figsize=(15, 10),
#     bins=50,
#     edgecolor="black"
# )

# plt.suptitle("Weather Features Distribution")
# plt.tight_layout()
# plt.show()

#----kiem tra bat thuong 
# fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# for i, column in enumerate(train.columns):
#     sns.boxplot(
#         y=train[column],
#         ax=axes.flat[i]
#     )

#     axes.flat[i].set_title(column)

# for i in range(len(train.columns), len(axes.flat)):
#     axes.flat[i].set_visible(False)

# plt.tight_layout()
# plt.show()

#---- kiem tra tuong quan voi 3 gio tuong lai
# analysis = train[FEATURES].copy()

# for h in [1, 2, 3]:
#     analysis[f"target_{h}h"] = (
#         analysis["temperature_2m"].shift(-h)
#     )

# targets = [
#     "target_1h",
#     "target_2h",
#     "target_3h"
# ]

# corr = analysis.corr().loc[FEATURES, targets]

# plt.figure(figsize=(8, 6))

# sns.heatmap(
#     corr,
#     annot=True,
#     cmap="coolwarm",
#     vmin=-1,
#     vmax=1,
#     fmt=".2f"
# )

# plt.title("Feature Correlation with Future Temperature")
# plt.tight_layout()
# plt.show()

# print(corr)

# kiem tra các khung gio qua khu
temperature = train["temperature_2m"]

fig, ax = plt.subplots(figsize=(15, 5))

plot_acf(
    temperature,
    lags=168,
    missing="conservative",
    ax=ax
)

plt.title("Temperature Autocorrelation")
plt.xlabel("Lag (hours)")
plt.ylabel("Autocorrelation")
plt.show()