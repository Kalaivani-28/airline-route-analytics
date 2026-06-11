import pandas as pd
import numpy as np
import json

np.random.seed(42)

routes = [
    ("DEL","BOM","Delhi","Mumbai",1400),
    ("DEL","BLR","Delhi","Bangalore",1740),
    ("BOM","BLR","Mumbai","Bangalore",840),
    ("DEL","HYD","Delhi","Hyderabad",1500),
    ("BOM","CCU","Mumbai","Kolkata",1650),
    ("DEL","CCU","Delhi","Kolkata",1300),
    ("BLR","HYD","Bangalore","Hyderabad",500),
    ("BOM","GOI","Mumbai","Goa",450),
    ("DEL","AMD","Delhi","Ahmedabad",900),
    ("BLR","CCU","Bangalore","Kolkata",1870),
    ("DEL","COK","Delhi","Kochi",2100),
    ("BOM","PNQ","Mumbai","Pune",120),
]

airlines = ["IndiGo","Air India","SpiceJet","Vistara","GoAir"]
airline_share = [0.35, 0.22, 0.18, 0.15, 0.10]

months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
month_demand = [0.85,0.80,0.90,0.78,0.82,0.88,0.95,0.98,0.87,1.0,0.92,1.0]

records = []
for month_idx, (month, demand_factor) in enumerate(zip(months, month_demand)):
    for origin, dest, orig_name, dest_name, dist in routes:
        for airline, share in zip(airlines, airline_share):
            flights_per_month = int(np.random.randint(20, 60) * share)
            base_load = 0.72 + demand_factor * 0.15
            load_factor = min(0.99, base_load + np.random.normal(0, 0.05))
            capacity = 180
            passengers = int(capacity * load_factor * flights_per_month)
            base_fare = 2500 + dist * 1.8 + demand_factor * 800
            avg_fare = base_fare * (0.85 + np.random.uniform(0, 0.3))
            revenue = passengers * avg_fare
            delay_base = 18 + (1 - load_factor) * 30 + np.random.exponential(10)
            avg_delay = round(max(0, delay_base + np.random.normal(0, 5)), 1)
            on_time = round(max(0.45, min(0.98, 1 - (avg_delay / 120))), 2)
            fuel_cost = flights_per_month * dist * 3.2
            staff_cost = flights_per_month * 45000
            total_cost = fuel_cost + staff_cost + flights_per_month * 20000
            profit = revenue - total_cost
            records.append({
                "month": month,
                "month_num": month_idx + 1,
                "origin": origin,
                "destination": dest,
                "origin_city": orig_name,
                "dest_city": dest_name,
                "route": f"{origin}-{dest}",
                "route_name": f"{orig_name} → {dest_name}",
                "distance_km": dist,
                "airline": airline,
                "flights": flights_per_month,
                "capacity": capacity,
                "passengers": passengers,
                "load_factor": round(load_factor, 3),
                "avg_fare_inr": round(avg_fare, 0),
                "revenue_inr": round(revenue, 0),
                "total_cost_inr": round(total_cost, 0),
                "profit_inr": round(profit, 0),
                "avg_delay_min": avg_delay,
                "on_time_pct": on_time,
                "demand_index": round(demand_factor, 2),
            })

df = pd.DataFrame(records)
df.to_csv("data/airline_data.csv", index=False)

# Summary stats for dashboard
summary = {
    "total_passengers": int(df["passengers"].sum()),
    "total_revenue": int(df["revenue_inr"].sum()),
    "total_profit": int(df["profit_inr"].sum()),
    "avg_load_factor": round(df["load_factor"].mean() * 100, 1),
    "avg_on_time": round(df["on_time_pct"].mean() * 100, 1),
    "total_flights": int(df["flights"].sum()),
    "routes_count": df["route"].nunique(),
    "airlines_count": df["airline"].nunique(),
}

# Monthly revenue
monthly = df.groupby(["month","month_num"]).agg(
    revenue=("revenue_inr","sum"),
    passengers=("passengers","sum"),
    flights=("flights","sum"),
    load_factor=("load_factor","mean"),
    profit=("profit_inr","sum"),
    on_time=("on_time_pct","mean"),
).reset_index().sort_values("month_num")
monthly_data = monthly.to_dict("records")

# Route performance
route_perf = df.groupby("route_name").agg(
    revenue=("revenue_inr","sum"),
    passengers=("passengers","sum"),
    profit=("profit_inr","sum"),
    load_factor=("load_factor","mean"),
    avg_delay=("avg_delay_min","mean"),
    on_time=("on_time_pct","mean"),
    distance=("distance_km","first"),
    flights=("flights","sum"),
).reset_index().sort_values("revenue", ascending=False)
route_data = route_perf.to_dict("records")

# Airline performance
airline_perf = df.groupby("airline").agg(
    revenue=("revenue_inr","sum"),
    passengers=("passengers","sum"),
    profit=("profit_inr","sum"),
    load_factor=("load_factor","mean"),
    on_time=("on_time_pct","mean"),
    flights=("flights","sum"),
).reset_index().sort_values("revenue", ascending=False)
airline_data = airline_perf.to_dict("records")

# ML: Delay prediction features
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder

df_ml = df.copy()
le = LabelEncoder()
df_ml["airline_enc"] = le.fit_transform(df_ml["airline"])
df_ml["route_enc"] = le.fit_transform(df_ml["route"])

features = ["distance_km","load_factor","demand_index","airline_enc","route_enc","month_num","flights"]
X = df_ml[features]
y = df_ml["avg_delay_min"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=50, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = round(r2_score(y_test, y_pred), 3)
mae = round(mean_absolute_error(y_test, y_pred), 2)

importances = dict(zip(features, [round(float(x)*100,1) for x in model.feature_importances_]))

# Revenue forecast (simple trend)
monthly_rev = monthly[["month","month_num","revenue"]].copy()
X_trend = monthly_rev["month_num"].values.reshape(-1,1)
y_trend = monthly_rev["revenue"].values
trend_model = Ridge()
trend_model.fit(X_trend, y_trend)
next_months = np.array([13,14,15]).reshape(-1,1)
forecast = [int(x) for x in trend_model.predict(next_months)]

# Seasonal demand heatmap data
heat = df.groupby(["month_num","route"])["load_factor"].mean().reset_index()
heat_pivot = heat.pivot(index="route", columns="month_num", values="load_factor").round(3)
heatmap_data = {
    "routes": list(heat_pivot.index),
    "months": [months[i-1] for i in heat_pivot.columns],
    "values": heat_pivot.values.tolist()
}

all_data = {
    "summary": summary,
    "monthly": monthly_data,
    "routes": route_data,
    "airlines": airline_data,
    "ml": {"r2": r2, "mae": mae, "importances": importances, "features": features},
    "forecast": {"months": ["Jan 2026","Feb 2026","Mar 2026"], "values": forecast},
    "heatmap": heatmap_data,
    "months_list": months,
}

with open("data/dashboard_data.json", "w") as f:
    json.dump(all_data, f, indent=2)

print(f"Dataset: {len(df)} records")
print(f"Summary: {summary}")
print(f"ML R2: {r2}, MAE: {mae} min")
print("Data generated!")
