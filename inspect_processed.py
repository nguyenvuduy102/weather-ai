import numpy as np
import joblib

data = np.load("data/processed_data_12h_6f.npz")

X_train = data["X_train"]
y_train = data["y_train"]

scaler_y = joblib.load("models/scaler_y_12h_6f.pkl")

print("Input shape:", X_train.shape)
print("Output shape:", y_train.shape)

print("First input:")
print(X_train[0])

print("First output (scaled):")
print(y_train[0])

print("First output (Celsius):")
print(
    scaler_y.inverse_transform(
        y_train[0].reshape(-1, 1)
    ).flatten()
)

print("NaN in X:", np.isnan(X_train).sum())
print("NaN in y:", np.isnan(y_train).sum())

for split in ["train", "val", "test"]:
    X = data[f"X_{split}"]
    y = data[f"y_{split}"]

    print(f"\n===== {split.upper()} =====")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print("Valid X:", np.isfinite(X).all())
    print("Valid y:", np.isfinite(y).all())

    assert X.ndim == 3
    assert y.ndim == 2
    assert X.shape[0] == y.shape[0]
    # assert X.shape[1:] == (24, 11)
    # assert X.shape[1:] == (12, 11)
    assert X.shape[1:] == (
    int(data["lookback"]),
    len(data["features"])
)
    assert y.shape[1] == 3

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

print("\nAll checks passed!")