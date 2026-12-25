# Green Route

**Cleaner trucks for Bangladesh's garment exports.**

Green Route is a Streamlit app that estimates the CO₂ from trucking export containers from garment factories to Chattogram port. It compares three options:

- a **diesel truck** (today's default)
- an **electric truck charged from Bangladesh's grid**
- an **electric truck charged at a solar hub**

It also includes a machine-learning forecast that plans how many trucks a solar hub can charge the next day, based on the weather.


---

## Why this project

Garment exports are Bangladesh's largest export, and almost all export containers reach Chattogram port by road. Most of those trips are made by diesel trucks, some of them more than 300 km long. Electric trucks are often presented as the fix. But Bangladesh's electricity comes mostly from gas and coal, so the real question is **where the power comes from**. This app puts numbers on that.

## Routes modelled

| Factory | Location | Trip to Chattogram port |
|---|---|---|
| Karnaphuli EPZ | Chattogram | ≈ 6 km |
| Brandix Casualwear Bangladesh Ltd | Cumilla EPZ | ≈ 167 km |
| Sharaf Apparels Ltd | Ashulia, Savar | ≈ 300 km (approximate) |

Each truck carries one 40 ft container.

---

## What's in the app

The app has five pages. A factory switch (Karnaphuli / Cumilla / Savar) sits at the top of every page, and two settings sit in the sidebar: trucks per day and the share of charging done at night.

### 1. Compare trucks
CO₂ per container trip for each truck type, as cards, a bar chart and a table covering all three factories.

- **Diesel:** distance × litres per km × kg CO₂ per litre
- **Electric (grid):** distance × kWh per km ÷ charging efficiency × grid CO₂ per kWh
- **Electric (solar hub):** trucks charge from solar during the day. Night charging comes from the grid, so only the night share counts as grid CO₂.

### 2. Switch the fleet
A slider sets what share of the daily trucks goes electric, and you choose grid or solar charging. The page shows the CO₂ avoided, the diesel saved and the fuel cost saved per year.

### 3. Solar charging hub
How big a hub charging the chosen number of trucks each day would have to be, and what it would cost.

- **Solar capacity (MW)** = daily kWh × 365 ÷ annual solar yield
- **Battery (MWh)** = daily kWh × night share, to store daytime solar for night charging
- **Build cost** = capacity × cost per kW, plus battery size × cost per kWh

### 4. Charging forecast (machine learning)
Will the hub have enough sun tomorrow to charge the trucks?

- **Data:** 10 years (2015–2024) of daily weather from the [NASA POWER API](https://power.larc.nasa.gov/) for Cumilla EPZ (23.45° N, 91.19° E). It covers solar radiation, temperature, humidity, rainfall and wind. The app downloads this data live.
- **Target:** tomorrow's solar radiation (kWh/m² per day).
- **Inputs (features):** today's sunlight; sunlight 1, 2, 3 and 7 days ago; the 7-day average; temperature, humidity, rain and wind; and the season, encoded as sine and cosine of the day of the year.
- **Model:** a random forest (scikit-learn, 300 trees). It is compared with linear regression and with two simple baselines: "tomorrow = today" and "the monthly average".
- **Honest testing:** the model trains on 2015–2022 and is tested on 2023–2024, years it never saw. The page reports the average error and R² for every method.
- **From forecast to plan:** forecast sunlight × hub size × PV system efficiency gives the expected solar output. That output is turned into how many trucks solar can charge, and how much grid backup to book the day before. A monthly chart shows which months are hardest, the monsoon in particular.

### 5. Inputs & sources
Every value the app uses is shown, with its source or marked as an assumption. You can edit any value and all pages update.

---

## Data and sources

| Input | Value | Source |
|---|---|---|
| Diesel truck fuel use | 0.39 L/km | ICCT, average for the US heavy-truck fleet |
| CO₂ per litre of diesel | 2.66 kg | UK DESNZ/DEFRA conversion factors 2025 |
| Electric truck energy use | 1.1 kWh/km | Volvo FH Electric test, 40 t |
| Charging efficiency | 90% | **Assumption** |
| Bangladesh grid intensity | 0.591 kg CO₂/kWh | LowCarbonPower, 2025–26 |
| Solar yield | 1,227 kWh per kW per year | IEOM 2025 (NASA POWER gives about 1,383, so 1,227 is the more conservative figure) |
| Solar cost | $691/kW | IRENA 2024 |
| Battery storage cost | $192/kWh | IRENA 2024 |
| Diesel price | Tk 135/L | Government retail price, Dec 2026 |
| PV system efficiency | 80% | **Assumption** |
| Trucks per day, night share | 100, 50% | **Scenario settings**, adjustable in the sidebar |

Distances come from BEPZA and the factory addresses.

**Rule followed throughout:** each number is either quoted from a source or clearly labelled as an assumption or scenario setting.

## Limitations

- Fuel use and electric-truck energy figures come from studies abroad. Bangladeshi trucks, loads and roads may differ.
- Trip distances are approximate road distances. They don't account for congestion, idling or empty return trips.
- Grid CO₂ is a yearly average. The real intensity changes with the time of day.
- Hub costs exclude land, chargers, grid connection and the cost of the trucks themselves.
- The forecast uses one weather point (Cumilla EPZ) for every route.

---

## Run it yourself

```bash
https://cleaner-trucks-for-garment-exports-3w6dg4yrzcf2ssgyxufsod.streamlit.app/
git clone https://github.com/Sugarjelly99/Green-Route-a-more-sustainable-way-of-exporting-garments.git
cd Green-Route-a-more-sustainable-way-of-exporting-garments
pip install -r requirements.txt
streamlit run app.py
```

The app needs internet access to download NASA POWER data for the forecast page.

### Files

```
app.py                  # the whole app: calculations, ML model, pages
requirements.txt        # streamlit, pandas, numpy, requests, altair, scikit-learn
.streamlit/config.toml  # light and dark theme colours
```

## Built with

Python · Streamlit · pandas · NumPy · scikit-learn · Altair · NASA POWER API
