"""เตรียมข้อมูล -> baseline -> LSTM/GRU -> ประเมินผล -> บันทึกโมเดล"""
import json
from datetime import date, timedelta
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras
from data import fetch

WINDOW = 14  # ใช้ 14 วันย้อนหลังทำนายวันถัดไป
keras.utils.set_random_seed(42)

csv = Path("pm25_bangkok.csv")
if not csv.exists():
    fetch(date(2022, 8, 5), date.today() - timedelta(days=1)).to_csv(csv)
s = pd.read_csv(csv, index_col="date", parse_dates=True)["pm25"].asfreq("D")
print("จำนวนวัน:", len(s), "ขาดหาย:", int(s.isna().sum()))
s = s.ffill()  # เติมด้วยค่าก่อนหน้าเท่านั้น ไม่ใช้ข้อมูลอนาคต

# แบ่งตามเวลา 70/15/15
n = len(s)
i_val, i_test = int(n * 0.70), int(n * 0.85)
mean, std = s.iloc[:i_val].mean(), s.iloc[:i_val].std()  # คำนวณจาก train เท่านั้น
z = ((s - mean) / std).to_numpy()
X = np.array([z[i - WINDOW:i] for i in range(WINDOW, n)])[..., None]
y = z[WINDOW:]
idx = np.arange(WINDOW, n)
tr, va, te = idx < i_val, (idx >= i_val) & (idx < i_test), idx >= i_test

def metrics(true, pred):
    e = true - pred
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean()))}

actual = s.to_numpy()[WINDOW:]
preds = {"Naive": s.shift(1).to_numpy()[WINDOW:],
         "Moving Average 7": s.rolling(7).mean().shift(1).to_numpy()[WINDOW:]}
models = {}
for name, layer in [("LSTM", keras.layers.LSTM), ("GRU", keras.layers.GRU)]:
    m = keras.Sequential([keras.Input((WINDOW, 1)), layer(32), keras.layers.Dropout(0.2),
                          keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(0.005), loss="mse")
    m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=100, batch_size=32, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    preds[name] = m.predict(X, verbose=0).ravel() * std + mean
    models[name] = m

result = {k: {"val": metrics(actual[va], p[va]), "test": metrics(actual[te], p[te])}
          for k, p in preds.items()}
best = min(models, key=lambda k: result[k]["val"]["MAE"])  # เลือกจาก validation ไม่ใช่ test
models[best].save("model.keras")
json.dump({"mean": float(mean), "std": float(std), "window": WINDOW, "best": best,
           "metrics": result}, open("meta.json", "w"), indent=2)
table = pd.DataFrame({k: {f"{a} {b}": v for a, d in r.items() for b, v in d.items()}
                      for k, r in result.items()}).T.round(2)
table.to_csv("results.csv")
print(table, "\nโมเดล deep learning ที่เลือก:", best)

dates = s.index[WINDOW:][te]
plt.figure(figsize=(10, 4))
plt.plot(dates, actual[te], label="Actual")
plt.plot(dates, preds[best][te], label=best)
plt.plot(dates, preds["Naive"][te], label="Naive", alpha=0.4)
plt.ylabel("PM2.5 (ug/m3)")
plt.legend()
plt.tight_layout()
plt.savefig("test_forecast.png", dpi=150)
