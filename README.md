# ✈️ Indian Airline Route Analytics Dashboard

**Business Analytics Project | Targeting: Sabre Business Analytics Engineer Role**
**By: Kalaivani V | B.Tech CSE (2027) | SRM University, Chennai**

---

## 📌 Project Overview

This project performs end-to-end business analytics on Indian domestic airline route data — covering revenue management, network performance, seasonal demand, operational efficiency, and predictive modelling.

The analysis directly mirrors core product areas at **Sabre Technologies**: market analysis, network planning, scheduling, pricing, revenue management, and retail intelligence.

---

## 🎯 Business Problem

> *"Which airline routes are underperforming in revenue, experiencing high delays, and missing yield optimisation opportunities — and what should airlines do about it?"*

This question was reformulated as a structured analytics problem, solved using data analysis, visualisation, and machine learning — the same approach expected of a **Business Analytics Engineer** at Sabre.

---

## 📊 Dataset

| Attribute | Detail |
|-----------|--------|
| Records | 720 (12 routes × 5 airlines × 12 months) |
| Routes | 12 major Indian domestic routes (DEL, BOM, BLR, HYD, CCU, GOI, AMD, COK, PNQ) |
| Airlines | IndiGo, Air India, SpiceJet, Vistara, GoAir |
| Period | FY 2025 (January – December) |
| Features | Revenue, passengers, load factor, delay, on-time %, profit, demand index |

---

## 🛠️ Tools & Technologies

| Category | Tools Used |
|----------|-----------|
| Data Analysis | Python, pandas, numpy |
| Machine Learning | scikit-learn (Random Forest Regressor) |
| Visualisation | Chart.js (interactive HTML dashboard) |
| Dashboard | Pure HTML/CSS/JavaScript (no server needed) |
| Version Control | Git, GitHub |

---

## 🤖 Machine Learning: Flight Delay Predictor

A **Random Forest Regressor** was trained to predict average flight delay in minutes.

- **Features**: Load factor, distance, seasonality (month), demand index, airline, route, number of flights
- **MAE**: 8.26 minutes
- **Key finding**: Load factor is the strongest predictor (34% importance) — higher occupancy leads to longer boarding and tighter turnarounds, cascading into delays

---

## 💡 Key Business Insights

1. **Mumbai–Goa** has the highest average delay (35 min) and lowest on-time rate (71%) despite a healthy load factor. Scheduling 20-min buffer time on this route could push OTP above 82%.

2. **Delhi–Kochi and Bangalore–Kolkata** are the highest revenue routes but remain under-scheduled. Adding 2–3 weekly frequencies could yield ₹4–6 Cr additional monthly revenue.

3. **Revenue forecast** using trend modelling projects Q1 2026 revenue of ₹390–398 Cr — a stable 2–3% growth trend.

4. **GoAir** achieves the highest load factor (86.3%) but the poorest on-time performance (72.7%) — suggesting over-booking or tight turnaround practices.

5. **Seasonal demand peaks** in October and December (demand index = 1.0). Reducing discounted seat inventory in September could significantly improve yield.

---

## 🗂️ Project Structure

```
airline-analytics/
├── data/
│   ├── generate_data.py       # Dataset generation + ML model
│   ├── airline_data.csv       # Full 720-record dataset
│   └── dashboard_data.json    # Processed data for dashboard
├── analysis.py                # Standalone Python analysis script
├── dashboard.html             # Interactive analytics dashboard
└── README.md
```

---

## 🚀 How to Run

### View the Dashboard
Simply open `dashboard.html` in any web browser. No server or installation required.

### Run the Python Analysis
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python analysis.py
```

### Regenerate the Dataset
```bash
python data/generate_data.py
```

---

## 📈 Dashboard Features

- **Overview**: KPI cards, monthly revenue trend, passenger trends, route revenue comparison, Q1 2026 forecast
- **Route Performance**: Full route table with load factor, delay, OTP, profit metrics + scatter plot
- **Airline Analysis**: Market share pie chart, airline scorecards, competitive benchmarking
- **Demand & Seasonality**: Load factor heatmap (12 routes × 12 months), OTP trends, flight volume
- **ML Predictor**: Interactive delay prediction tool with feature importance breakdown
- **Business Insights**: 6 actionable recommendations framed as airline business strategy

---

## 🔗 Relevance to Sabre Technologies

| Sabre Product Area | This Project |
|-------------------|-------------|
| Revenue Management | Yield analysis, seasonal pricing recommendations |
| Network Planning | Route performance, capacity optimisation |
| Market Analysis | Airline benchmarking, market share analysis |
| Scheduling | Delay analysis, buffer time modelling |
| Retail Intelligence | Load factor × pricing correlation |
| Applied ML | Random Forest delay prediction model |

---

*This project was built to demonstrate business analytics skills for the Sabre Business Analytics Engineer role (Bangalore, 2027 batch).*
