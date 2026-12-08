
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dữ liệu
data = np.load("data/processed_data_12h_6f.npz")

X_test = data["X_test"]
y_test = data["y_test"]

features = data["features"].tolist()

# 2. Load model và scaler
model = load_model("models/best_lstm_12h_6f.keras")

scaler_X = joblib.load("models/scaler_X_12h_6f.pkl")
scaler_y = joblib.load("models/scaler_y_12h_6f.pkl")

# 3. Dự đoán
y_pred = model.predict(X_test, verbose=1)

# 4. Chuyển dữ liệu về độ C
def inverse_temperature(values):
    return scaler_y.inverse_transform(
        values.reshape(-1, 1)
    ).reshape(values.shape)


y_true = inverse_temperature(y_test)
y_pred = inverse_temperature(y_pred)

# 5. Persistence Baseline
# Giả định nhiệt độ 3 giờ tới
# bằng nhiệt độ hiện tại

last_input = scaler_X.inverse_transform(
    X_test[:, -1, :]
)

temp_index = features.index("temperature_2m")

last_temperature = last_input[:, temp_index]

y_baseline = np.repeat(
    last_temperature.reshape(-1, 1),
    3,
    axis=1
)

# 6. Tính các chỉ số đánh giá
results = []

for name, predictions in [
    ("LSTM", y_pred),
    ("Persistence", y_baseline)
]:
    for h in range(3):

        actual = y_true[:, h]
        predicted = predictions[:, h]

        mae = mean_absolute_error(
            actual, predicted
        )

        mse = mean_squared_error(
            actual, predicted
        )

        rmse = np.sqrt(mse)

        r2 = r2_score(actual, predicted)

        results.append({
            "Model": name,
            "Horizon": f"+{h + 1}h",
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

results_df = pd.DataFrame(results)

print("\n===== MODEL EVALUATION =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/evaluation_12h_6f.csv",
    index=False
)

# 7. Sai số tổng thể
print("\n===== OVERALL LSTM =====")

print(
    "MAE:",
    mean_absolute_error(
        y_true.flatten(),
        y_pred.flatten()
    )
)

print(
    "RMSE:",
    np.sqrt(mean_squared_error(
        y_true.flatten(),
        y_pred.flatten()
    ))
)

# 8. Vẽ biểu đồ dự đoán
fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 12)
)

N = 168

for h in range(3):

    axes[h].plot(
        y_true[:N, h],
        label="Actual",
        linewidth=2
    )

    axes[h].plot(
        y_pred[:N, h],
        label="LSTM",
        linestyle="--"
    )

    axes[h].plot(
        y_baseline[:N, h],
        label="Persistence",
        alpha=0.6
    )

    axes[h].set_title(
        f"Temperature Prediction +{h + 1}h"
    )

    axes[h].set_xlabel("Sample")
    axes[h].set_ylabel("Temperature (°C)")
    axes[h].legend()
    axes[h].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/prediction_comparison_12h_6f.png",
    dpi=150
)

plt.show()
