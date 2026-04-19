import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm

df = pd.read_csv("data.csv")

df["lag1"] = df["qty_sold"].shift(1)
df["lag2"] = df["qty_sold"].shift(2)
df = df.dropna()

X = df[["lag1","lag2"]]
y = df["qty_sold"]

model = RandomForestRegressor()
model.fit(X,y)

pred = model.predict(X.tail(2))

avg = np.mean(pred)
std = np.std(pred)

lead_time = 3
z = norm.ppf(0.95)

safety = z * std * np.sqrt(lead_time)
rop = avg * lead_time + safety

print("Prediction:", pred)
print("Safety Stock:", safety)
print("Reorder Point:", rop)