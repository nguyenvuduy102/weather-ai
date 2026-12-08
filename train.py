
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# 1. Thiết lập seed
tf.keras.utils.set_random_seed(42)

# 2. Load dữ liệu
data = np.load("data/processed_data_12h_6f.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# 3. Xác định kích thước đầu vào và đầu ra
TIMESTEPS = X_train.shape[1]
FEATURES = X_train.shape[2]
HORIZON = y_train.shape[1]

# 4. Xây dựng mô hình
model = Sequential([
    Input(shape=(TIMESTEPS, FEATURES)),

    LSTM(64, return_sequences=True),

    Dropout(0.2),

    LSTM(32),

    Dropout(0.2),

    Dense(16, activation="relu"),

    Dense(HORIZON)
])

# 5. Compile mô hình
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# 6. Tạo thư mục lưu kết quả
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 7. Callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),

    ModelCheckpoint(
        filepath="models/best_lstm_12h_6f.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=0.000001,
        verbose=1
    )
]

# 8. Huấn luyện
history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=100,
    batch_size=64,

    callbacks=callbacks,

    shuffle=True,
    verbose=1
)

# 9. Lưu lịch sử huấn luyện
history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "results/training_history_12h_6f.csv",
    index=False
)

# 10. Vẽ biểu đồ Loss và MAE
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs = range(1, len(history.history["loss"]) + 1)

axes[0].plot(
    epochs,
    history.history["loss"],
    label="Training Loss"
)

axes[0].plot(
    epochs,
    history.history["val_loss"],
    label="Validation Loss"
)

axes[0].set_title("Model Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    epochs,
    history.history["mae"],
    label="Training MAE"
)

axes[1].plot(
    epochs,
    history.history["val_mae"],
    label="Validation MAE"
)

axes[1].set_title("Model MAE")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MAE")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/training_history_12h_6f.png",
    dpi=150
)

plt.show()

print("Training completed!")
print("Best model: models/best_lstm_12h_6f.keras")
