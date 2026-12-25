import altair as alt
import pandas as pd
import numpy as np
import re
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit.components.v1 as components

st.set_page_config(page_title="Green Route", page_icon="🚚", layout="wide")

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



# ---------- Look ----------
# Light mode follows the EcoTrack-style reference: off-white sidebar with page navigation,
# white rounded cards, one pale-mint highlight card per page, black text.
# Dark mode keeps its earlier colours for now (to be redesigned later).
IS_DARK = getattr(st.context.theme, "type", None) == "dark"
P = (
    {  # dark mode (unchanged for now)
        "page": "#18181b", "text": "#dcfce7", "muted": "#a7b5ab",
        "card": "#dcfce7", "card-border": "#bbf7d0", "card-text": "#0a0a0a", "card-sub": "#14532d",
        "hl": "#dcfce7", "hl-border": "#4ade80", "ring": "rgba(21, 128, 61, .14)", "note": "#15803d",
        "side": "#000000", "side-text": "#ffffff", "side-muted": "#cbd5cf", "side-line": "#dcfce7",
        "nav-active": "#dcfce7", "nav-active-text": "#0a0a0a",
        "field": "#dcfce7", "field-text": "#0a0a0a", "field-border": "#bbf7d0",
        "promo": "#1f4a3b", "promo-text": "#ffffff", "promo-icon": "#dcfce7",
        "bar": "#86efac", "bar-hl": "#dcfce7", "bar-hl-stroke": "#4ade80",
        "green": "#4ade80", "grey": "#d4d4d8", "on-grey": "#0a0a0a", "dot-ring": "rgba(5, 46, 22, .55)",
        "diesel": "#93c5fd", "grid": "#f9a8d4", "solar": "#fde047", "on-solar": "#0a0a0a",
    }
    if IS_DARK else
    {  # light mode: off-white page, white cards, pale mint highlights, black text
        "page": "#f3f4ef", "text": "#111111", "muted": "#5d645e",
        "card": "#ffffff", "card-border": "#e2e5dc", "card-text": "#111111", "card-sub": "#4f5650",
        "hl": "#dcfce7", "hl-border": "#bbf7d0", "ring": "rgba(21, 128, 61, .10)", "note": "#15803d",
        "side": "#f8f9f4", "side-text": "#111111", "side-muted": "#5d645e", "side-line": "#e2e5dc",
        "nav-active": "#dcfce7", "nav-active-text": "#111111",
        "field": "#ffffff", "field-text": "#111111", "field-border": "#d9ddd2",
        "promo": "#1f4a3b", "promo-text": "#ffffff", "promo-icon": "#dcfce7",
        "bar": "#2f6656", "bar-hl": "#dcfce7", "bar-hl-stroke": "#2f6656",
        "green": "#15803d", "grey": "#a1a1aa", "on-grey": "#111111", "dot-ring": "rgba(17, 17, 17, .25)",
        "diesel": "#1d4ed8", "grid": "#be185d", "solar": "#ca8a04", "on-solar": "#111111",
    }
)
SERIES = {"Diesel truck": P["diesel"], "Electric truck (grid)": P["grid"], "Electric truck (solar hub)": P["solar"]}
VARS = ":root{" + "".join(f"--{k}:{v};" for k, v in P.items()) + "}"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&display=swap');
html, body, [class*="css"], .stApp, .stApp * { font-family: 'DM Sans', system-ui, sans-serif; }
.stApp [data-testid="stIconMaterial"], .stApp [class*="material-symbols"] { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

/* ----- sidebar ----- */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--side-line); }
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--side-text) !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--side-muted) !important; }
.brand { display: flex; align-items: center; gap: 12px; margin: -8px 0 22px; }
.brand .logo { width: 44px; height: 44px; border-radius: 50%; background: #1f4a3b; display: flex; align-items: center; justify-content: center; flex: none; }
.brand .name { font-size: 21px; font-weight: 700; color: var(--side-text); letter-spacing: -0.01em; line-height: 1.1; }
.side-kicker { font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--side-muted) !important; margin: 18px 0 2px; }

/* page navigation: a radio group drawn as a list of pills */
.st-key-nav, .st-key-nav [data-testid="stRadio"], .st-key-nav [role="radiogroup"] { width: 100% !important; }
.st-key-nav [role="radiogroup"] { gap: 2px; }
.st-key-nav [role="radiogroup"] > div { width: 100%; }
.st-key-nav label[data-testid="stRadioOption"], .st-key-nav label[data-baseweb="radio"] {
  width: 100%; margin: 0; padding: 10px 14px; border-radius: 12px; cursor: pointer; transition: background .15s; }
.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]),
.st-key-nav label[data-baseweb="radio"] > div:first-child { display: none; }
.st-key-nav label p { font-size: 15.5px !important; font-weight: 600; color: var(--side-muted) !important; display: flex; align-items: center; gap: 14px; }
.st-key-nav label p [role="img"] { font-size: 21px !important; font-weight: 300 !important; }
.st-key-nav label:hover { background: rgba(0, 0, 0, .04); }
.st-key-nav label[data-selected="true"], .st-key-nav label:has(input:checked) { background: var(--nav-active); }
.st-key-nav label[data-selected="true"] p, .st-key-nav label:has(input:checked) p { color: var(--nav-active-text) !important; }

/* sidebar settings fields */
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
  background: var(--field) !important; border-color: var(--field-border) !important; border-radius: 10px !important; }
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button { color: var(--field-text) !important; background-color: transparent; }

.promo { background: var(--promo); color: var(--promo-text); border-radius: 18px; padding: 18px; margin-top: 26px; font-size: 13.5px; line-height: 1.5; }
.promo .ic { width: 40px; height: 40px; border-radius: 50%; background: var(--promo-icon); display: flex; align-items: center; justify-content: center; margin-bottom: 12px; }
.promo b { display: block; font-size: 15px; margin-bottom: 4px; color: var(--promo-text); }

/* ----- page header ----- */
.page-title { font-size: 46px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.08; color: var(--text); margin: 0 0 8px; }
.page-sub { font-size: 15.5px; color: var(--muted); line-height: 1.55; max-width: 720px; margin: 0 0 6px; }
.st-key-factory_pick [data-testid="stButtonGroup"] { background: var(--card-border); padding: 4px; border-radius: 999px; display: inline-flex; float: right; }
.st-key-factory_pick button { border: 0 !important; border-radius: 999px !important; background: transparent !important; padding: 6px 16px !important; }
.st-key-factory_pick button p { font-weight: 600; color: var(--muted); }
.st-key-factory_pick button[kind$="Active"], .st-key-factory_pick button[aria-checked="true"] { background: var(--card) !important; box-shadow: 0 1px 3px rgba(0,0,0,.10); }
.st-key-factory_pick button[kind$="Active"] p, .st-key-factory_pick button[aria-checked="true"] p { color: var(--text); }

/* ----- cards ----- */
@keyframes tilt  { 0% { transform: rotate(0); } 20% { transform: rotate(-3deg); } 45% { transform: rotate(3deg); } 70% { transform: rotate(-1.5deg); } 100% { transform: rotate(0); } }
@keyframes tilt2 { 0% { transform: rotate(0); } 20% { transform: rotate(-3deg); } 45% { transform: rotate(3deg); } 70% { transform: rotate(-1.5deg); } 100% { transform: rotate(0); } }
.cards { display: flex; flex-wrap: wrap; gap: 18px; margin: 10px 0 14px; }
.card { flex: 1 1 170px; min-width: 0; position: relative; overflow: hidden; display: flex; flex-direction: column; gap: 10px;
        background: var(--card); border: 1px solid var(--card-border); border-radius: 22px; padding: 26px 28px;
        cursor: pointer; outline: none; transform-origin: 50% 60%; }
.card:active { animation: tilt2 .6s ease-in-out; }
.card:focus:not(:active) { animation: tilt .6s ease-in-out; }
.card:focus-visible { box-shadow: 0 0 0 3px var(--green); }
@media (prefers-reduced-motion: reduce) { .card:focus, .card:active { animation: none; } }
.card.hl { background: var(--hl); border-color: var(--hl-border); }
.card > * { position: relative; z-index: 1; }
.card.hl::after { content: ""; position: absolute; top: -62px; right: -62px; width: 130px; height: 130px; border-radius: 50%;
                  border: 22px solid var(--ring); pointer-events: none; }
.card .lab { display: flex; align-items: center; gap: 8px; font-size: 12.5px; font-weight: 700; letter-spacing: .12em;
             text-transform: uppercase; color: var(--card-sub); }
.card .val { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; color: var(--card-text); }
.card .num { font-size: clamp(30px, 3.2vw, 46px); font-weight: 600; letter-spacing: -0.03em; line-height: 1; }
.card .unit { font-size: 15px; font-weight: 600; color: var(--card-sub); }
.card .sub { font-size: 14px; font-weight: 500; color: var(--card-sub); }
.card .note { font-size: 13.5px; font-weight: 600; color: var(--note); }
.dot { width: 10px; height: 10px; border-radius: 50%; flex: none; box-shadow: 0 0 0 1.5px var(--dot-ring); }

/* ----- panels: sections that hold a chart or table ----- */
.st-key-panel_a, .st-key-panel_b, .st-key-panel_c, .st-key-panel_d, .st-key-panel_e, .st-key-panel_f {
  background: var(--card); border: 1px solid var(--card-border); border-radius: 22px; padding: 26px 30px 18px; margin: 4px 0 14px; }
.panel-title { font-size: 19px; font-weight: 700; color: var(--card-text); margin: 0; }
.panel-sub { font-size: 14px; color: var(--card-sub); margin: 2px 0 4px; }

.strip { display: flex; flex-wrap: wrap; gap: 8px 26px; margin: 8px 0 4px; font-size: 14.5px; color: var(--muted); }
.strip b { color: var(--text); }
.take { background: var(--hl); border: 1px solid var(--hl-border); border-radius: 18px;
        padding: 16px 22px; margin: 8px 0 14px; color: var(--card-text); font-size: 14.5px; line-height: 1.55; }

.tbl-wrap { overflow-x: auto; margin: 6px 0 4px; }
.tbl { width: 100%; min-width: 560px; border-collapse: separate; border-spacing: 0; font-size: 14.5px; color: var(--card-text); }
.tbl th, .tbl td { padding: 11px 10px; border: 0 !important; border-bottom: 1px solid var(--card-border) !important; text-align: left; }
.tbl tbody tr:last-child td { border-bottom: 0 !important; }
.tbl th { font-size: 12px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--card-sub); }
.tbl td.num, .tbl th.num { text-align: right; font-variant-numeric: tabular-nums; }
.tbl tbody tr:last-child td { border-bottom: 0; }

.costbar { display: flex; height: 40px; margin: 10px 0 8px; border-radius: 10px; overflow: hidden; font-size: 13.5px; font-weight: 600; }
.costbar .seg { display: flex; align-items: center; min-width: 0; padding: 0 14px; white-space: nowrap; overflow: hidden; }
.costbar .solar { background: var(--solar); color: var(--on-solar); }
.costbar .battery { background: var(--grey); color: var(--on-grey); }

/* inputs page */
.st-key-inputs_card [data-testid="stHorizontalBlock"] { border-bottom: 1px solid var(--card-border); padding: 6px 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"]:last-child { border-bottom: 0; }
.st-key-inputs_card p { color: var(--card-text) !important; margin: 0; font-size: 14.5px; }
.st-key-inputs_card .hdr { color: var(--card-sub); font-size: 12px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.st-key-inputs_card [data-baseweb="input"], .st-key-inputs_card [data-testid="stNumberInputContainer"] { background: #ffffff !important; border-radius: 10px !important; }
.st-key-inputs_card input, .st-key-inputs_card [data-testid="stNumberInputContainer"] button { color: #111111 !important; background: #ffffff !important; }
.st-key-theme_sync { display: none; }
"""
st.markdown(f"<style>{VARS}{CSS}</style>", unsafe_allow_html=True)

# Switching Light/Dark in the app menu doesn't rerun the app, so st.context.theme would keep
# the old value. This watcher checks the page background and, when it no longer matches the
# colours drawn, presses the hidden "Sync theme" button to rerun once.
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


# ---------- Building blocks ----------
def split_value(text):
    """'311 kg CO₂' -> ('311', 'kg CO₂'), so the number is big and the unit small."""
    m = re.match(r"^([$]?[-+]?[\d.,]+)\s+(.+)$", text)
    return (m.group(1), m.group(2)) if m else (text, "")


def cards(items, highlight=None):
    """items: (label, value, sub, note, dot colour or None). Every card is pale mint."""
    html = ""
    for k, (label, value, sub, note, colour) in enumerate(items):
        num, unit = split_value(value)
        dot = f'<span class="dot" style="background: var(--{colour})"></span>' if colour else ""
        u = f'<span class="unit">{unit}</span>' if unit else ""
        n = f'<div class="note">{note}</div>' if note else ""
        s = f'<div class="sub">{sub}</div>' if sub else ""
        html += (f'<div class="card hl" tabindex="0"><div class="lab">{dot}{label}</div>'
                 f'<div class="val"><span class="num">{num}</span>{u}</div>{s}{n}</div>')
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def table(df, decimals=None):
    decimals = decimals or {}
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    head = "".join(f'<th class="{"num" if c in nums else ""}">{c}</th>' for c in df.columns)
    body = ""
    for _, row in df.iterrows():
        cells = "".join(
            f'<td class="num">{row[c]:,.{decimals.get(c, 0)}f}</td>' if c in nums else f"<td>{row[c]}</td>"
            for c in df.columns
        )
        body += f"<tr>{cells}</tr>"
    st.markdown(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>',
                unsafe_allow_html=True)


def panel_head(title, sub=""):
    s = f'<div class="panel-sub">{sub}</div>' if sub else ""
    st.markdown(f'<div class="panel-title">{title}</div>{s}', unsafe_allow_html=True)


def takeaway(text):
    st.markdown(f'<div class="take"><b>Takeaway:</b> {text}</div>', unsafe_allow_html=True)


def chart_style(chart):
    return chart.configure(background="transparent").configure_view(strokeWidth=0).configure_axis(
        grid=True, gridColor=P["card-border"], gridDash=[3, 3], domain=False, ticks=False,
        labelColor=P["card-sub"], titleColor=P["card-sub"], labelFontSize=12, labelFont="DM Sans", titleFont="DM Sans",
    )


def truck_bars(values, label="kg CO₂ per trip"):
    """One bar per truck type: blue diesel, pink grid, yellow solar hub."""
    df = pd.DataFrame({"Mode": list(values.keys()), label: list(values.values())})
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=6, height=30).encode(
        y=alt.Y("Mode:N", sort=list(values.keys()), title=None, axis=alt.Axis(labelLimit=220, grid=False)),
        x=alt.X(f"{label}:Q"),
        color=alt.Color("Mode:N", scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())), legend=None),
        tooltip=["Mode", alt.Tooltip(f"{label}:Q", format=",.0f")],
    ).properties(height=46 * len(values) + 40)
    st.altair_chart(chart_style(chart), width="stretch")


def page_header(title, sub):
    left, right = st.columns([3, 1.35], vertical_alignment="top")
    left.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{sub}</div>', unsafe_allow_html=True)
    return right


LEAF = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#dcfce7" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>'
        '<path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>')
TRUCK = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#dcfce7" stroke-width="2" '
         'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 18V6a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v11a1 1 0 0 0 1 1h2"/>'
         '<path d="M15 18H9"/><path d="M19 18h2a1 1 0 0 0 1-1v-3.65a1 1 0 0 0-.22-.62l-3.48-4.35A1 1 0 0 0 17.52 8H14"/>'
         '<circle cx="17" cy="18" r="2"/><circle cx="7" cy="18" r="2"/></svg>')
BOLT = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#1f4a3b" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/></svg>')

# ---------- Sidebar: brand, page navigation, settings ----------
PAGES = {
    "trucks": ":material/local_shipping: Compare trucks",
    "fleet": ":material/swap_horiz: Switch the fleet",
    "hub": ":material/solar_power: Solar charging hub",
    "forecast": ":material/insights: Charging forecast",
    "inputs": ":material/menu_book: Inputs & sources",
}
SHORT = {"Karnaphuli EPZ": "Karnaphuli", "Brandix, Cumilla EPZ": "Cumilla", "Sharaf Apparels, Savar": "Savar"}

with st.sidebar:
    st.markdown(f'<div class="brand"><div class="logo">{TRUCK}</div><div class="name">Green<br>Route</div></div>',
                unsafe_allow_html=True)
    page = st.radio("Page", list(PAGES), format_func=PAGES.get, key="nav", label_visibility="collapsed")
    st.markdown('<div class="side-kicker">Settings</div>', unsafe_allow_html=True)
    trucks_per_day = st.number_input("Trucks per day", min_value=1, max_value=5000, value=100, step=10)
    night_label = st.selectbox("Share of charging at night", ["0% (all midday)", "20%", "50%", "100%"], index=2)
    night_share = int(night_label.split("%")[0]) / 100
    st.markdown(f'<div class="promo"><div class="ic">{BOLT}</div><b>Garment exports, cleaner</b>'
                'Every number comes from a cited source or a labelled assumption. See Inputs & sources.</div>',
                unsafe_allow_html=True)
    st.button("Sync theme", key="theme_sync")  # hidden; pressed by the theme watcher

# Inputs live in session state, so edits survive switching pages
values = {}
for row in DEFAULTS.itertuples():
    values[row.key] = st.session_state.get(f"v_{row.key}", float(row.Value))


def factory_picker(slot):
    """Pill switch (like 'This week / This month') to choose the factory; shared by every page."""
    with slot:
        choice = st.segmented_control(
            "Factory", [SHORT[f] for f in FACTORIES["Factory"]], key="factory_pick",
            default=st.session_state.get("factory_short", "Savar"), label_visibility="collapsed",
        )
    st.session_state["factory_short"] = choice or st.session_state.get("factory_short", "Savar")
    return {v: k for k, v in SHORT.items()}[st.session_state["factory_short"]]


i = dict(values)
i["night_share"] = night_share
i["trucks_per_day"] = trucks_per_day
D, G, S = "Diesel truck", "Electric truck (grid)", "Electric truck (solar hub)"


def route(factory):
    km = int(FACTORIES.loc[FACTORIES["Factory"] == factory, "Distance (km)"].iloc[0])
    return km, co2_per_trip(km, i), km * i["kwh_per_km"] / i["charge_eff"]


def route_strip(factory, km):
    st.markdown(f'<div class="strip"><span><b>{factory}</b> → Chattogram port</span><span>≈ {km} km</span>'
                '<span>1 container (40 ft) per truck</span></div>', unsafe_allow_html=True)


# ---------- Page: Compare trucks ----------
if page == "trucks":
    slot = page_header("Compare trucks", "How much CO₂ does one container trip to Chattogram port cause, by diesel truck, "
                       "by electric truck on the grid, and by electric truck charged at a solar hub?")
    factory = factory_picker(slot)
    km, trip, kwh_per_trip = route(factory)
    route_strip(factory, km)
    g, sh = trip[G] / trip[D] - 1, trip[S] / trip[D] - 1
    cards([
        (D, f"{trip[D]:.0f} kg CO₂", f"per trip · {km * i['diesel_l_per_km']:.0f} L diesel", "today's default", "diesel"),
        (G, f"{trip[G]:.0f} kg CO₂", f"per trip · {kwh_per_trip:.0f} kWh", f"{g:+.0%} vs diesel", "grid"),
        (S, f"{trip[S]:.0f} kg CO₂", f"per trip · {night_share:.0%} charged from grid at night", f"{sh:+.0%} vs diesel", "solar"),
    ], highlight=2)
    with st.container(key="panel_a"):
        panel_head("CO₂ per trip", f"{factory} → Chattogram port")
        truck_bars(trip)
    with st.container(key="panel_b"):
        panel_head("All three factories", "kg CO₂ per container trip")
        rows = [{"Factory": r["Factory"], "Distance (km)": r["Distance (km)"], **co2_per_trip(r["Distance (km)"], i)}
                for r in FACTORIES.to_dict("records")]
        table(pd.DataFrame(rows).rename(columns={D: "Diesel", G: "Electric, grid", S: "Electric, solar hub"}))
    takeaway(f"An electric truck on today's grid cuts CO₂ by about {-g:.0%}, because Bangladesh's power is mostly gas "
             f"and coal. Charging from solar takes the cut to about {-sh:.0%}. The long trips from Savar and Cumilla "
             "are where cleaner trucks save the most.")

# ---------- Page: Switch the fleet ----------
elif page == "fleet":
    slot = page_header("Switch the fleet", f"What if part of the {trucks_per_day} daily trucks on this route went electric? "
                       "Savings are per year, against the same trips by diesel truck.")
    factory = factory_picker(slot)
    km, trip, kwh_per_trip = route(factory)
    route_strip(factory, km)
    a, b = st.columns([2, 1])
    share = a.slider("Share of trucks switched to electric (%)", 0, 100, 20, step=5) / 100
    source = b.radio("Electric trucks charge from", ["Grid", "Solar hub"], index=1, horizontal=True)
    option = G if source == "Grid" else S
    switched = trucks_per_day * share
    litres_saved = switched * 365 * km * i["diesel_l_per_km"]
    cards([
        ("CO₂ avoided per year", f"{switched * 365 * (trip[D] - trip[option]) / 1000:,.0f} t",
         f"{switched:.0f} electric trucks a day", f"charged from {source.lower()}", "grid" if source == "Grid" else "solar"),
        ("Diesel saved per year", f"{litres_saved:,.0f} L", "fewer litres burned", None, None),
        ("Fuel cost saved", f"{litres_saved * i['diesel_price_tk'] / 1e7:,.1f} crore Tk", f"diesel at Tk {i['diesel_price_tk']:.0f} per L", None, None),
    ], highlight=0)
    with st.container(key="panel_c"):
        panel_head("CO₂ avoided as more trucks switch", "Tonnes per year")
        shares = list(range(0, 101, 5))
        curve = pd.DataFrame({
            "% of trucks switched": shares * 2,
            "Charging": ["Charged from grid"] * len(shares) + ["Charged at solar hub"] * len(shares),
            "t CO₂ per year": [trucks_per_day * s / 100 * 365 * (trip[D] - trip[G]) / 1000 for s in shares]
                              + [trucks_per_day * s / 100 * 365 * (trip[D] - trip[S]) / 1000 for s in shares],
        })
        line = alt.Chart(curve).mark_line(strokeWidth=3).encode(
            x="% of trucks switched:Q", y="t CO₂ per year:Q",
            color=alt.Color("Charging:N", scale=alt.Scale(domain=["Charged from grid", "Charged at solar hub"],
                                                          range=[P["grid"], P["solar"]]),
                            legend=alt.Legend(orient="top", title=None)),
        ).properties(height=300)
        st.altair_chart(chart_style(line), width="stretch")
    takeaway("Every truck switched saves the same diesel either way, but solar charging roughly doubles the CO₂ saved "
             "compared with grid charging.")

# ---------- Page: Solar charging hub ----------
elif page == "hub":
    slot = page_header("Solar charging hub", f"How big would a hub charging {trucks_per_day} trucks a day need to be, and what "
                       f"would it cost? Trucks that charge at night ({night_share:.0%}) need batteries that store daytime solar.")
    factory = factory_picker(slot)
    km, trip, kwh_per_trip = route(factory)
    route_strip(factory, km)
    h = hub(km, i)
    total = h["solar_cost"] + h["battery_cost"]
    cards([
        ("Solar panels needed", f"{h['solar_mw']:.1f} MW", f"at {i['solar_yield']:,.0f} kWh per kW per year", None, "solar"),
        ("Battery for nights", f"{h['battery_mwh']:.1f} MWh", f"{night_share:.0%} of charging at night", None, None),
        ("Build cost", f"${total:.1f} million", "solar + batteries", None, None),
        ("CO₂ avoided per year", f"{trucks_per_day * 365 * (trip[D] - trip[S]) / 1000:,.0f} t", "vs. diesel trucks", None, None),
    ], highlight=0)
    with st.container(key="panel_d"):
        panel_head("Where the build cost goes", f"Electricity needed: {h['kwh_day']:,.0f} kWh a day "
                   f"({trucks_per_day} trucks × {kwh_per_trip:.0f} kWh)")
        st.markdown(
            f'<div class="costbar"><div class="seg solar" style="flex:{h["solar_cost"]:.3f} 1 0">Solar panels · ${h["solar_cost"]:.1f} M</div>'
            f'<div class="seg battery" style="flex:{h["battery_cost"]:.3f} 1 0">Batteries · ${h["battery_cost"]:.1f} M</div></div>',
            unsafe_allow_html=True,
        )
        panel_head("Hub size for each factory")
        hub_rows = []
        for r in FACTORIES.to_dict("records"):
            hh, t = hub(r["Distance (km)"], i), co2_per_trip(r["Distance (km)"], i)
            hub_rows.append({"Factory": r["Factory"], "Trip (km)": r["Distance (km)"], "Solar (MW)": hh["solar_mw"],
                             "Battery (MWh)": hh["battery_mwh"], "Cost ($ M)": hh["solar_cost"] + hh["battery_cost"],
                             "CO₂ avoided (t per year)": trucks_per_day * 365 * (t[D] - t[S]) / 1000})
        table(pd.DataFrame(hub_rows), {"Solar (MW)": 1, "Battery (MWh)": 1, "Cost ($ M)": 1})
    takeaway("Most of the cost is the panels. Charging more trucks at midday shrinks the battery, "
             "and the hub only pays off on long routes.")

# ---------- Page: Charging forecast (ML) ----------
elif page == "forecast":
    slot = page_header("Charging forecast", "Will the hub have enough sun tomorrow to charge the trucks? A random forest "
                       "(scikit-learn) learns tomorrow's sunlight from today's weather, using 10 years of daily NASA POWER "
                       "data for Cumilla EPZ. It learns from 2015–2022 and is tested on 2023–2024, which it never saw.")
    factory = factory_picker(slot)
    km, trip, kwh_per_trip = route(factory)
    h = hub(km, i)
    try:
        weather = nasa_daily(23.45, 91.19)
        scores, result, importance = train_forecast(weather)
    except Exception as err:  # NASA unreachable or changed
        st.error(f"Couldn't load NASA weather data right now ({type(err).__name__}). Try again in a minute.")
        st.stop()

    plan = result.copy()
    plan["solar_kwh"] = plan["forecast"] * h["solar_mw"] * 1000 * i["pv_efficiency"]
    plan["trucks_solar"] = np.minimum(np.floor(plan["solar_kwh"] / kwh_per_trip), trucks_per_day)
    plan["grid_kwh"] = (h["kwh_day"] - plan["solar_kwh"]).clip(lower=0)

    day = st.columns([1, 2])[0].date_input("Day to plan for (2023–2024 test period)", value=plan.index[-1].date(),
                        min_value=plan.index[0].date(), max_value=plan.index[-1].date())
    row = plan.loc[pd.Timestamp(day)] if pd.Timestamp(day) in plan.index else plan.iloc[-1]
    cards([
        ("Trucks charged by solar", f"{row['trucks_solar']:.0f} of {trucks_per_day}", f"{kwh_per_trip:.0f} kWh per truck", "day-ahead plan", None),
        ("Forecast sunlight", f"{row['forecast']:.1f} kWh/m²", f"actual: {row['actual']:.1f}", None, "solar"),
        ("Hub solar output", f"{row['solar_kwh']:,.0f} kWh", f"need {h['kwh_day']:,.0f} kWh", None, None),
        ("Grid backup needed", f"{row['grid_kwh']:,.0f} kWh", "book the day before", None, "grid"),
    ], highlight=0)

    with st.container(key="panel_e"):
        by_month = plan.groupby(plan.index.month)["trucks_solar"].mean()
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        month_df = pd.DataFrame({"Month": [months[m - 1] for m in by_month.index], "Trucks": by_month.values})
        worst = month_df.loc[month_df["Trucks"].idxmin()]
        month_df["hardest"] = month_df["Month"] == worst["Month"]
        panel_head("Trucks the sun can charge", f"Average per day, by month (of {trucks_per_day})")
        bars = alt.Chart(month_df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=46).encode(
            x=alt.X("Month:N", sort=months, title=None, axis=alt.Axis(labelAngle=0, grid=False)),
            y=alt.Y("Trucks:Q", title=None),
            color=alt.condition("datum.hardest", alt.value(P["bar-hl"]), alt.value(P["bar"])),
            stroke=alt.condition("datum.hardest", alt.value(P["bar-hl-stroke"]), alt.value(None)),
            strokeWidth=alt.value(1.5),
            tooltip=["Month", alt.Tooltip("Trucks:Q", format=".0f")],
        )
        label = alt.Chart(month_df[month_df["hardest"]]).mark_text(dy=-14, fontWeight="bold", color=P["card-text"]).encode(
            x=alt.X("Month:N", sort=months), y="Trucks:Q", text=alt.Text("Trucks:Q", format=".0f"))
        st.altair_chart(chart_style((bars + label).properties(height=300)), width="stretch")
    takeaway(f"On {(plan['grid_kwh'] > 0).mean():.0%} of days the panels alone can't charge all {trucks_per_day} trucks. "
             f"{worst['Month']} is the hardest month, at about {worst['Trucks']:.0f} trucks a day from solar. "
             "A day-ahead forecast lets the hub book grid power or shift charging before those days.")

    with st.container(key="panel_f"):
        panel_head("How accurate is the forecast?", "Tested on 2023–2024, which the model never saw")
        table(scores, {"Average error (kWh/m² per day)": 2, "R² (1 = perfect)": 2})
        sc = scores.set_index("Method")["Average error (kWh/m² per day)"]
        better = (sc["Baseline: monthly average"] - sc["Random forest"]) / sc["Baseline: monthly average"]
        st.caption(f"The random forest is off by about {sc['Random forest']:.2f} kWh/m² per day, "
                   + (f"{better:.0%} better than using the monthly average." if better > 0
                      else "no better than using the monthly average."))
        with st.expander("What the model relies on"):
            imp = pd.DataFrame({"Input": importance.index, "Importance": importance.values})
            st.altair_chart(chart_style(alt.Chart(imp).mark_bar(cornerRadiusEnd=6, color=P["bar"]).encode(
                y=alt.Y("Input:N", sort="-x", title=None, axis=alt.Axis(grid=False)), x="Importance:Q",
            ).properties(height=320)), width="stretch")

# ---------- Page: Inputs & sources ----------
else:
    page_header("Inputs & sources", "Each value is quoted from a source or marked as an assumption. "
                "Edit any value and every page updates.")
    FORMATS = {"solar_yield": ("%.0f", 10.0), "solar_cost_per_kw": ("%.0f", 10.0),
               "battery_cost_per_kwh": ("%.0f", 5.0), "diesel_price_tk": ("%.0f", 1.0),
               "grid_co2_per_kwh": ("%.3f", 0.005)}
    with st.container(key="inputs_card"):
        widths = [3, 1.4, 1.6, 2.6]
        hdr = st.columns(widths, vertical_alignment="center")
        for col, name in zip(hdr, ["Parameter", "Value", "Unit", "Source"]):
            col.markdown(f'<span class="hdr">{name}</span>', unsafe_allow_html=True)
        for row in DEFAULTS.itertuples():
            c = st.columns(widths, vertical_alignment="center")
            c[0].markdown(row.Parameter)
            fmt, stp = FORMATS.get(row.key, ("%.2f", 0.01))
            v = c[1].number_input(row.Parameter, value=values[row.key], step=stp, format=fmt,
                                  key=f"w_{row.key}", label_visibility="collapsed")
            st.session_state[f"v_{row.key}"] = v
            c[2].markdown(row.Unit)
            c[3].markdown(row.Source)
    if st.button("Reset all to sourced values"):
        for row in DEFAULTS.itertuples():
            st.session_state.pop(f"v_{row.key}", None)
            st.session_state.pop(f"w_{row.key}", None)
        st.rerun()
