import altair as alt
import pandas as pd
import numpy as np
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit.components.v1 as components

st.set_page_config(page_title="Cleaner trucks for garment exports", layout="wide")

# ---------- Data ----------
# Inputs from the spreadsheet. Scenario settings (night share, trucks per day)
# are in the sidebar instead.
DEFAULTS = pd.DataFrame(
    [
        ["diesel_l_per_km", "Diesel truck fuel use", 0.39, "L per km", "ICCT review: US fleet average"],
        ["co2_per_litre", "CO2 per litre of diesel", 2.66, "kg CO2e per L", "UK DESNZ/DEFRA 2025"],
        ["kwh_per_km", "Electric truck energy use", 1.1, "kWh per km", "Volvo FH Electric 40 t test"],
        ["charge_eff", "Charging efficiency", 0.90, "share", "Assumption, no source yet"],
        ["grid_co2_per_kwh", "Bangladesh grid carbon intensity", 0.591, "kg CO2e per kWh", "LowCarbonPower 2025-26"],
        ["solar_yield", "Solar yield", 1227, "kWh per kW per year", "IEOM 2025 Bangladesh study"],
        ["solar_cost_per_kw", "Solar installed cost", 691, "$ per kW", "IRENA 2024"],
        ["battery_cost_per_kwh", "Battery storage cost", 192, "$ per kWh", "IRENA 2024"],
        ["diesel_price_tk", "Diesel price", 135, "Tk per L", "Govt retail price, Dec 2026"],
        ["pv_efficiency", "Solar system efficiency", 0.80, "share", "Assumption: typical value (used by the forecast)"],
    ],
    columns=["key", "Parameter", "Value", "Unit", "Source"],
)

FACTORIES = pd.DataFrame(
    {
        "Factory": ["Karnaphuli EPZ", "Brandix, Cumilla EPZ", "Sharaf Apparels, Savar"],
        "Location": ["North Patenga, Chattogram", "Cumilla EPZ, Cumilla", "Ashulia, Savar"],
        "Distance (km)": [6, 167, 300],
    }
)


# ---------- Calculations (same as the Colab notebook) ----------
def co2_per_trip(km, i):
    diesel = km * i["diesel_l_per_km"] * i["co2_per_litre"]
    grid = km * i["kwh_per_km"] / i["charge_eff"] * i["grid_co2_per_kwh"]
    solar = grid * i["night_share"]  # night charging comes from the grid
    return {"Diesel truck": diesel, "Electric truck (grid)": grid, "Electric truck (solar hub)": solar}


def hub(km, i):
    kwh_day = km * i["kwh_per_km"] / i["charge_eff"] * i["trucks_per_day"]
    solar_mw = kwh_day * 365 / i["solar_yield"] / 1000
    battery_mwh = kwh_day * i["night_share"] / 1000
    solar_cost = solar_mw * 1000 * i["solar_cost_per_kw"] / 1e6
    battery_cost = battery_mwh * 1000 * i["battery_cost_per_kwh"] / 1e6
    return {
        "kwh_day": kwh_day,
        "solar_mw": solar_mw,
        "battery_mwh": battery_mwh,
        "solar_cost": solar_cost,
        "battery_cost": battery_cost,
    }


@st.cache_data
def nasa_solar_yield(lat, lon, efficiency=0.80):
    url = (
        "https://power.larc.nasa.gov/api/temporal/climatology/point"
        f"?parameters=ALLSKY_SFC_SW_DWN&community=RE&latitude={lat}&longitude={lon}&format=JSON"
    )
    sun = requests.get(url, timeout=30).json()["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
    return sun["ANN"] * 365 * efficiency



@st.cache_data(show_spinner="Downloading 10 years of NASA weather data…", ttl=24 * 3600)
def nasa_daily(lat, lon, start="20150101", end="20241231"):
    params = "ALLSKY_SFC_SW_DWN,T2M,RH2M,PRECTOTCORR,WS2M"
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           f"?parameters={params}&community=RE&latitude={lat}&longitude={lon}"
           f"&start={start}&end={end}&format=JSON")
    data = requests.get(url, timeout=120).json()["properties"]["parameter"]
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(-999, np.nan).dropna()  # NASA marks missing days as -999
    return df.rename(columns={"ALLSKY_SFC_SW_DWN": "sun", "T2M": "temp", "RH2M": "humidity",
                              "PRECTOTCORR": "rain", "WS2M": "wind"})


FEATURES = ["sun", "sun_lag1", "sun_lag2", "sun_lag3", "sun_lag7", "sun_avg7",
            "temp", "humidity", "rain", "wind", "season_sin", "season_cos"]


@st.cache_resource(show_spinner="Training the forecast model…")
def train_forecast(weather):
    """Learn tomorrow's sunlight from today's weather. Train 2015–2022, test 2023–2024."""
    df = weather.copy()
    df["target"] = df["sun"].shift(-1)
    for lag in [1, 2, 3, 7]:
        df[f"sun_lag{lag}"] = df["sun"].shift(lag)
    df["sun_avg7"] = df["sun"].rolling(7).mean()
    doy = df.index.dayofyear
    df["season_sin"], df["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df = df.dropna()
    train, test = df[df.index < "2023-01-01"], df[df.index >= "2023-01-01"]

    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf.fit(train[FEATURES], train["target"])
    lin = LinearRegression().fit(train[FEATURES], train["target"])
    monthly = train.groupby(train.index.month)["target"].mean()
    preds = {
        "Baseline: tomorrow = today": test["sun"],
        "Baseline: monthly average": pd.Series(test.index.month.map(monthly), index=test.index),
        "Linear regression": pd.Series(lin.predict(test[FEATURES]), index=test.index),
        "Random forest": pd.Series(rf.predict(test[FEATURES]), index=test.index),
    }
    scores = pd.DataFrame({
        name: {"Average error (kWh/m² per day)": mean_absolute_error(test["target"], p),
               "R² (1 = perfect)": r2_score(test["target"], p)}
        for name, p in preds.items()
    }).T.reset_index(names="Method")
    result = pd.DataFrame({"actual": test["target"], "forecast": preds["Random forest"]})
    result.index = result.index + pd.Timedelta(days=1)   # the day being forecast
    importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    return scores, result, importance


# ---------- Look (matches the wireframes, follows light / dark mode) ----------
# st.context.theme reads the theme the viewer picked (Light, Dark or system).
# Every colour below is a CSS variable, so nothing in the layout is hard-coded.
IS_DARK = getattr(st.context.theme, "type", None) == "dark"
P = (
    {  # dark mode: light green everywhere, light-green cards with black text
        "green": "#4ade80", "green-strong": "#86efac", "on-green": "#052e16",
        "card": "#dcfce7", "card-border": "#86efac", "card-text": "#0a0a0a", "card-sub": "#14532d",
        "hl": "#86efac", "hl-border": "#4ade80", "hl-label": "#052e16", "note": "#14532d",
        "side-label": "#052e16", "side-kicker": "#14532d", "grey": "#d4d4d8", "on-grey": "#0a0a0a",
        "step": "#86efac", "diesel": "#93c5fd", "grid": "#f9a8d4", "solar": "#fde047", "on-solar": "#0a0a0a",
    }
    if IS_DARK else
    {  # light mode: dark green, white cards with dark text
        "green": "#15803d", "green-strong": "#15803d", "on-green": "#ffffff",
        "card": "#ffffff", "card-border": "#e4e4e7", "card-text": "#18181b", "card-sub": "#52525b",
        "hl": "#f0fdf4", "hl-border": "#15803d", "hl-label": "#14532d", "note": "#15803d",
        "side-label": "#ffffff", "side-kicker": "#dcfce7", "grey": "#a1a1aa", "on-grey": "#18181b",
        "step": "#15803d", "diesel": "#1d4ed8", "grid": "#be185d", "solar": "#ca8a04", "on-solar": "#0a0a0a",
    }
)
GREEN = P["green"]
SERIES = {"Diesel truck": P["diesel"], "Electric truck (grid)": P["grid"], "Electric truck (solar hub)": P["solar"]}
VARS = ":root{" + "".join(f"--{k}:{v};" for k, v in P.items()) + "}"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: Inter, system-ui, sans-serif; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--side-label) !important; }
[data-testid="stSidebar"] .side-kicker { color: var(--side-kicker) !important; font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
h1 { font-size: 30px !important; font-weight: 700 !important; letter-spacing: -0.01em; padding-bottom: 4px !important; }
h3 { font-size: 17px !important; font-weight: 600 !important; padding-top: 12px !important; }
.block-container { padding-top: 2.5rem; }

.cards { display: flex; flex-wrap: wrap; gap: 16px; margin: 4px 0 8px; }
.card { flex: 1 1 150px; min-width: 0; display: flex; flex-direction: column; gap: 6px;
        background: var(--card); border: 1px solid var(--card-border); border-radius: 10px; padding: 18px; }
.card .lab { font-size: 13px; font-weight: 600; color: var(--card-sub); }
.card .big { font-size: clamp(20px, 2vw, 28px); font-weight: 700; color: var(--card-text); line-height: 1.2; overflow-wrap: anywhere; }
.card .sub { font-size: 13px; color: var(--card-sub); }
.card .note { font-size: 12px; font-weight: 600; color: var(--note); }
.card.hl { background: var(--hl); border: 2px solid var(--hl-border); padding: 17px; }
.card.hl .lab { color: var(--hl-label); }
.card .lab { display: flex; align-items: center; gap: 8px; }
.dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }

.strip { display: flex; flex-wrap: wrap; gap: 8px 24px; margin-bottom: 8px;
         background: var(--card); border: 1px solid var(--card-border); border-radius: 10px;
         padding: 14px 18px; font-size: 14px; color: var(--card-text); }

.tbl-wrap { overflow-x: auto; margin: 4px 0 8px; }
.tbl { width: 100%; min-width: 560px; border-collapse: separate; border-spacing: 0; font-size: 14px;
       background: var(--card); color: var(--card-text); border: 1px solid var(--card-border); border-radius: 10px; overflow: hidden; }
.tbl th, .tbl td { padding: 10px 12px; border-bottom: 1px solid var(--card-border); text-align: left; }
.tbl th { font-size: 13px; font-weight: 600; color: var(--card-sub); }
.tbl td.num, .tbl th.num { text-align: right; font-variant-numeric: tabular-nums; }
.tbl tbody tr:last-child td { border-bottom: 0; }
.st-key-inputs_card{ background: var(--card); border: 1px solid var(--card-border); border-radius: 10px; padding: 6px 16px 10px; gap: 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"]{ border-bottom: 1px solid var(--card-border); padding: 6px 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"]:last-child{ border-bottom: 0; }
.st-key-inputs_card p{ color: var(--card-text) !important; margin: 0; font-size: 14px; }
.st-key-inputs_card .hdr{ color: var(--card-sub); font-size: 13px; font-weight: 600; }
.st-key-inputs_card [data-baseweb="input"], .st-key-inputs_card [data-baseweb="input"] > div,
.st-key-inputs_card input, .st-key-inputs_card [data-testid="stNumberInputContainer"],
.st-key-inputs_card [data-testid="stNumberInputContainer"] button{ background: #ffffff !important; color: #0a0a0a !important; }
.st-key-inputs_card [data-testid="stNumberInputContainer"] button svg{ fill: #0a0a0a; color: #0a0a0a; }
.intro { background: var(--card); border: 1px solid var(--card-border); border-radius: 10px;
         padding: 14px 18px; margin: 4px 0 12px; color: var(--card-sub); font-size: 14px; line-height: 1.55; }
.intro b { color: var(--card-text); display: block; font-size: 15px; margin-bottom: 2px; }
.take { background: var(--hl); border: 1px solid var(--hl-border); border-radius: 10px;
        padding: 12px 18px; margin: 10px 0 4px; color: var(--card-text); font-size: 14px; line-height: 1.55; }
.step { font-size: 12px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--step); margin: 20px 0 -4px; }
.costbar { display: flex; height: 36px; margin-bottom: 8px; border-radius: 6px; overflow: hidden; font-size: 13px; font-weight: 600; }
.costbar .seg { display: flex; align-items: center; min-width: 0; padding: 0 12px; white-space: nowrap; overflow: hidden; }
.costbar .solar { background: var(--solar); color: var(--on-solar); }
.costbar .battery { background: var(--grey); color: var(--on-grey); }
"""
st.markdown(f"<style>{VARS}{CSS}.st-key-theme_sync{{display:none}}</style>", unsafe_allow_html=True)

# Switching Light/Dark in the app menu doesn't rerun the app, so st.context.theme would
# keep the old value. This watcher checks the page background and, when the theme no longer
# matches the colours drawn, presses the hidden "Sync theme" button to rerun once.
THEME_WATCHER = (
    f"""<script>
    const doc = window.parent.document;
    const drawn = "{'dark' if IS_DARK else 'light'}";
    let pressed = false;
    function shown() {{
      const app = doc.querySelector('.stApp');
      if (!app) return null;
      const rgb = getComputedStyle(app).backgroundColor.match(/\\d+/g);
      if (!rgb) return null;
      const light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
      return light < 128 ? 'dark' : 'light';
    }}
    setInterval(() => {{
      const t = shown();
      if (t && t !== drawn && !pressed) {{
        const btn = doc.querySelector('.st-key-theme_sync button');
        if (btn) {{ pressed = true; btn.click(); }}
      }}
    }}, 400);
    </script>"""
)
if hasattr(st, "iframe"):          # Streamlit 1.5x and later
    st.iframe(THEME_WATCHER, height=1)
else:                              # older Streamlit
    components.html(THEME_WATCHER, height=0)


def cards(items):
    """items: list of (label, big, sub, note, colour-key or None).
    All cards share one look; a truck card gets a dot in its chart colour."""
    html = ""
    for label, big, sub, note, colour in items:
        dot = f'<span class="dot" style="background: var(--{colour})"></span>' if colour else ""
        n = f'<div class="note">{note}</div>' if note else ""
        html += f'<div class="card"><div class="lab">{dot}{label}</div><div class="big">{big}</div><div class="sub">{sub}</div>{n}</div>'
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def table(df, decimals=None):
    """Theme-coloured HTML table: white in light mode, light green in dark mode."""
    decimals = decimals or {}
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    head = "".join(f'<th class="{"num" if c in nums else ""}">{c}</th>' for c in df.columns)
    body = ""
    for _, row in df.iterrows():
        cells = ""
        for c in df.columns:
            v = row[c]
            if c in nums:
                cells += f'<td class="num">{v:,.{decimals.get(c, 0)}f}</td>'
            else:
                cells += f"<td>{v}</td>"
        body += f"<tr>{cells}</tr>"
    st.markdown(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def truck_bars(values, label="kg CO₂ per trip"):
    """One bar per mode: blue diesel truck, pink grid, yellow solar hub, teal train."""
    df = pd.DataFrame({"Mode": list(values.keys()), label: list(values.values())})
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Mode:N", sort=list(values.keys()), title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{label}:Q"),
        color=alt.Color("Mode:N", scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())), legend=None),
        tooltip=["Mode", alt.Tooltip(f"{label}:Q", format=",.0f")],
    ).properties(height=46 * len(values) + 40)
    st.altair_chart(chart, width="stretch")


def intro(question, how):
    """Box at the top of a tab: the question it answers and how to read it."""
    st.markdown(f'<div class="intro"><b>{question}</b>{how}</div>', unsafe_allow_html=True)


def takeaway(text):
    st.markdown(f'<div class="take"><b>Takeaway:</b> {text}</div>', unsafe_allow_html=True)


def step(text):
    st.markdown(f'<div class="step">{text}</div>', unsafe_allow_html=True)


# ---------- Header and sidebar ----------
st.title("Cleaner trucks for garment exports")
st.caption(
    "Garment containers travel from factories to Chattogram port by diesel truck. "
    "How much CO₂ would electric trucks save, how big a solar charging hub would they need, "
    "and can machine learning help plan the charging?"
)

with st.sidebar:
    st.markdown('<div class="side-kicker">Settings</div>', unsafe_allow_html=True)
    st.header("Route settings")
    factory = st.selectbox("Factory", FACTORIES["Factory"], index=2)
    st.selectbox("Destination", ["Chattogram port"])
    trucks_per_day = st.number_input("Trucks per day", min_value=1, max_value=5000, value=100, step=10)
    night_label = st.selectbox("Share of charging at night", ["0% (all midday)", "20%", "50%", "100%"], index=2)
    night_share = int(night_label.split("%")[0]) / 100
    st.caption("These settings apply to every tab. All other values are on the Inputs tab.")
    st.button("Sync theme", key="theme_sync")  # hidden; pressed by the theme watcher

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1 · Compare trucks", "2 · Switch the fleet", "3 · Solar charging hub", "4 · Charging forecast (ML)", "Inputs & sources"]
)

# Inputs tab first, so its edited values feed every other tab
with tab5:
    intro("Where every number comes from",
          "Each value is quoted from a source, or marked as an assumption. Edit any value and every tab updates.")
    FORMATS = {"solar_yield": ("%.0f", 10.0), "solar_cost_per_kw": ("%.0f", 10.0),
               "battery_cost_per_kwh": ("%.0f", 5.0), "diesel_price_tk": ("%.0f", 1.0),
               "grid_co2_per_kwh": ("%.3f", 0.005)}
    values = {}
    with st.container(key="inputs_card"):
        widths = [3, 1.4, 1.6, 2.6]
        hdr = st.columns(widths, vertical_alignment="center")
        for col, name in zip(hdr, ["Parameter", "Value", "Unit", "Source"]):
            col.markdown(f'<span class="hdr">{name}</span>', unsafe_allow_html=True)
        for row in DEFAULTS.itertuples():
            c = st.columns(widths, vertical_alignment="center")
            c[0].markdown(row.Parameter)
            fmt, stp = FORMATS.get(row.key, ("%.2f", 0.01))
            values[row.key] = c[1].number_input(
                row.Parameter, value=float(row.Value), step=stp, format=fmt,
                key=row.key, label_visibility="collapsed",
            )
            c[2].markdown(row.Unit)
            c[3].markdown(row.Source)

i = dict(values)
i["night_share"] = night_share
i["trucks_per_day"] = trucks_per_day

km = int(FACTORIES.loc[FACTORIES["Factory"] == factory, "Distance (km)"].iloc[0])
trip = co2_per_trip(km, i)
kwh_per_trip = km * i["kwh_per_km"] / i["charge_eff"]
D, G, S = "Diesel truck", "Electric truck (grid)", "Electric truck (solar hub)"

# ---------- Tab 1: Compare trucks ----------
with tab1:
    intro("How much CO₂ does one container trip to the port cause?",
          "Each truck carries one 40 ft container from the factory to Chattogram port. "
          "We compare today's diesel truck with an electric truck charged from the national grid, "
          "and one charged at a solar hub. Pick the factory in the sidebar.")
    st.markdown(
        f'<div class="strip"><span><b>Route:</b> {factory} → Chattogram port</span>'
        f'<span>≈ {km} km</span><span>1 container (40 ft) per truck</span></div>',
        unsafe_allow_html=True,
    )
    g, sh = trip[G] / trip[D] - 1, trip[S] / trip[D] - 1
    cards([
        (D, f"{trip[D]:.0f} kg CO₂", f"per trip · {km * i['diesel_l_per_km']:.0f} L diesel", "today's default", "diesel"),
        (G, f"{trip[G]:.0f} kg CO₂", f"per trip · {kwh_per_trip:.0f} kWh", f"{g:+.0%} vs diesel", "grid"),
        (S, f"{trip[S]:.0f} kg CO₂", f"per trip · {night_share:.0%} of charging from grid at night", f"{sh:+.0%} vs diesel", "solar"),
    ])
    step("By truck type, selected route")
    truck_bars(trip)
    step("All three factories")
    rows = [{"Factory": r["Factory"], "Distance (km)": r["Distance (km)"], **co2_per_trip(r["Distance (km)"], i)}
            for r in FACTORIES.to_dict("records")]
    table(pd.DataFrame(rows).rename(columns={D: "Diesel (kg)", G: "Electric, grid (kg)", S: "Electric, solar hub (kg)"}))
    takeaway(f"An electric truck on today's grid cuts CO₂ by about {-g:.0%}, because Bangladesh's power is mostly "
             f"gas and coal. Charging from solar takes the cut to about {-sh:.0%}. Distance matters most: "
             "the long trips from Savar and Cumilla are where cleaner trucks save the most.")

# ---------- Tab 2: Switch the fleet ----------
with tab2:
    intro("What if some of the trucks on this route went electric?",
          f"Move the slider to switch part of the {trucks_per_day} daily trucks to electric, and choose where they charge. "
          "Savings are per year, against the same trips by diesel truck.")
    a, b = st.columns([2, 1])
    share = a.slider("Share of trucks switched to electric (%)", 0, 100, 20, step=5) / 100
    source = b.radio("Electric trucks charge from", ["Grid", "Solar hub"], index=1, horizontal=True)
    option = G if source == "Grid" else S
    switched = trucks_per_day * share
    co2_avoided_t = switched * 365 * (trip[D] - trip[option]) / 1000
    litres_saved = switched * 365 * km * i["diesel_l_per_km"]
    cards([
        ("CO₂ avoided per year", f"{co2_avoided_t:,.0f} t", f"{switched:.0f} electric trucks a day · {source.lower()}", None, "grid" if source == "Grid" else "solar"),
        ("Diesel saved per year", f"{litres_saved:,.0f} L", "fewer litres burned", None, None),
        ("Fuel cost saved per year", f"Tk {litres_saved * i['diesel_price_tk'] / 1e7:,.1f} crore", f"diesel at Tk {i['diesel_price_tk']:.0f} per L", None, None),
    ])
    step("CO₂ avoided as more trucks switch")
    shares = list(range(0, 101, 5))
    curve = pd.DataFrame(
        {"Charged from grid": [trucks_per_day * s / 100 * 365 * (trip[D] - trip[G]) / 1000 for s in shares],
         "Charged at solar hub": [trucks_per_day * s / 100 * 365 * (trip[D] - trip[S]) / 1000 for s in shares]},
        index=pd.Index(shares, name="% of trucks switched"),
    )
    st.line_chart(curve, y_label="t CO₂ avoided per year", color=[P["grid"], P["solar"]])
    takeaway("Every truck switched saves the same diesel either way, but solar charging roughly doubles the CO₂ saved "
             "compared with grid charging.")

# ---------- Tab 3: Solar charging hub ----------
h = hub(km, i)
with tab3:
    intro("How big would a solar charging hub need to be, and what would it cost?",
          f"The hub charges {trucks_per_day} trucks a day for this route. Panels produce power only in daytime, so "
          f"trucks that charge at night ({night_share:.0%}, set in the sidebar) need batteries that store daytime solar.")
    total = h["solar_cost"] + h["battery_cost"]
    cards([
        ("Electricity needed per day", f"{h['kwh_day']:,.0f} kWh", f"{trucks_per_day} trucks × {kwh_per_trip:.0f} kWh", None, None),
        ("Solar panels needed", f"{h['solar_mw']:.1f} MW", f"at {i['solar_yield']:,.0f} kWh per kW per year", None, "solar"),
        ("Battery for night charging", f"{h['battery_mwh']:.1f} MWh", f"{night_share:.0%} of charging at night", None, None),
        ("Build cost", f"${total:.1f} M", "solar + batteries", None, None),
        ("CO₂ avoided per year", f"{trucks_per_day * 365 * (trip[D] - trip[S]) / 1000:,.0f} t", "vs. diesel trucks", None, None),
    ])
    step("Where the build cost goes")
    st.markdown(
        f'<div class="costbar"><div class="seg solar" style="flex:{h["solar_cost"]:.3f} 1 0">Solar panels · ${h["solar_cost"]:.1f} M</div>'
        f'<div class="seg battery" style="flex:{h["battery_cost"]:.3f} 1 0">Batteries · ${h["battery_cost"]:.1f} M</div></div>',
        unsafe_allow_html=True,
    )
    step("Hub size for each factory")
    hub_rows = []
    for r in FACTORIES.to_dict("records"):
        hh, t = hub(r["Distance (km)"], i), co2_per_trip(r["Distance (km)"], i)
        hub_rows.append({"Factory": r["Factory"], "Trip (km)": r["Distance (km)"], "Solar (MW)": hh["solar_mw"],
                         "Battery (MWh)": hh["battery_mwh"], "Cost ($ M)": hh["solar_cost"] + hh["battery_cost"],
                         "CO₂ avoided (t per year)": trucks_per_day * 365 * (t[D] - t[S]) / 1000})
    table(pd.DataFrame(hub_rows), {"Solar (MW)": 1, "Battery (MWh)": 1, "Cost ($ M)": 1})
    takeaway("Most of the cost is the panels. Charging more trucks at midday shrinks the battery, "
             "and the hub only pays off on long routes.")

# ---------- Tab 4: Charging forecast (ML) ----------
with tab4:
    intro("Will the hub have enough sun tomorrow to charge the trucks?",
          "A solar hub's output changes every day, especially in the monsoon. A machine-learning model "
          "(random forest, scikit-learn) learns tomorrow's sunlight from today's weather, using 10 years of daily "
          "NASA POWER data for Cumilla EPZ on the Dhaka–Chattogram highway. It learns from 2015–2022 and is tested on "
          "2023–2024, which it never saw. Each forecast is turned into a charging plan for the hub sized on tab 3.")
    try:
        weather = nasa_daily(23.45, 91.19)
        scores, result, importance = train_forecast(weather)
    except Exception as err:  # NASA unreachable or changed
        st.error(f"Couldn't load NASA weather data right now ({type(err).__name__}). Try again in a minute.")
        st.stop()

    # turn sunlight into charging: hub output, trucks fully charged by solar, grid backup
    plan = result.copy()
    plan["solar_kwh"] = plan["forecast"] * h["solar_mw"] * 1000 * i["pv_efficiency"]
    plan["actual_kwh"] = plan["actual"] * h["solar_mw"] * 1000 * i["pv_efficiency"]
    plan["trucks_solar"] = np.minimum(np.floor(plan["solar_kwh"] / kwh_per_trip), trucks_per_day)
    plan["grid_kwh"] = (h["kwh_day"] - plan["solar_kwh"]).clip(lower=0)

    step("Step 1 · How accurate is the forecast?")
    table(scores, {"Average error (kWh/m² per day)": 2, "R² (1 = perfect)": 2})
    rf_err = scores.set_index("Method").loc["Random forest", "Average error (kWh/m² per day)"]
    base_err = scores.set_index("Method").loc["Baseline: monthly average", "Average error (kWh/m² per day)"]
    better = (base_err - rf_err) / base_err
    takeaway(
        f"The random forest is off by about {rf_err:.2f} kWh/m² per day on days it never saw, "
        + (f"{better:.0%} better than just using the monthly average." if better > 0
           else "no better than using the monthly average, so weather patterns add little here.")
    )

    step("Step 2 · Day-ahead charging plan")
    day = st.date_input("Day to plan for (2023–2024 test period)", value=plan.index[-1].date(),
                        min_value=plan.index[0].date(), max_value=plan.index[-1].date())
    row = plan.loc[pd.Timestamp(day)] if pd.Timestamp(day) in plan.index else plan.iloc[-1]
    cards([
        ("Forecast sunlight", f"{row['forecast']:.1f} kWh/m²", f"actual: {row['actual']:.1f}", None, "solar"),
        ("Hub solar output", f"{row['solar_kwh']:,.0f} kWh", f"need {h['kwh_day']:,.0f} kWh for {trucks_per_day} trucks", None, None),
        ("Trucks charged by solar", f"{row['trucks_solar']:.0f} of {trucks_per_day}", f"{kwh_per_trip:.0f} kWh per truck", None, None),
        ("Grid backup needed", f"{row['grid_kwh']:,.0f} kWh", "plan this the day before", None, "grid"),
    ])
    st.caption("Assumes the hub's battery can store the day's solar for trucks that charge at night.")

    step("Step 3 · Trucks the sun can charge, month by month")
    by_month = plan.groupby(plan.index.month)["trucks_solar"].mean()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_df = pd.DataFrame({"Month": [months[m - 1] for m in by_month.index], "Trucks charged by solar": by_month.values})
    st.altair_chart(
        alt.Chart(month_df).mark_bar(cornerRadiusEnd=4, color=P["solar"]).encode(
            x=alt.X("Month:N", sort=months, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Trucks charged by solar:Q", title=f"Average trucks a day (of {trucks_per_day})"),
            tooltip=["Month", alt.Tooltip("Trucks charged by solar:Q", format=".0f")],
        ).properties(height=260),
        width="stretch",
    )
    worst = month_df.loc[month_df["Trucks charged by solar"].idxmin()]
    short_days = (plan["grid_kwh"] > 0).mean()
    takeaway(f"On {short_days:.0%} of days the panels alone can't charge all {trucks_per_day} trucks. "
             f"{worst['Month']} is the hardest month, at about {worst['Trucks charged by solar']:.0f} trucks a day from solar. "
             "A day-ahead forecast lets the hub book grid power or shift charging before those days.")

    with st.expander("What the model relies on"):
        imp = pd.DataFrame({"Input": importance.index, "Importance": importance.values})
        st.altair_chart(
            alt.Chart(imp).mark_bar(cornerRadiusEnd=4, color=P["green"]).encode(
                y=alt.Y("Input:N", sort="-x", title=None), x="Importance:Q",
            ).properties(height=320),
            width="stretch",
        )

