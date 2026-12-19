import altair as alt
import pandas as pd
import requests
import streamlit as st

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
    return {"Diesel": diesel, "Electric, grid": grid, "Electric, solar hub": solar}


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
        "diesel": "#93c5fd", "grid": "#f9a8d4", "solar": "#fde047", "on-solar": "#0a0a0a",
    }
    if IS_DARK else
    {  # light mode: dark green, white cards with dark text
        "green": "#15803d", "green-strong": "#15803d", "on-green": "#ffffff",
        "card": "#ffffff", "card-border": "#e4e4e7", "card-text": "#18181b", "card-sub": "#52525b",
        "hl": "#f0fdf4", "hl-border": "#15803d", "hl-label": "#14532d", "note": "#15803d",
        "side-label": "#ffffff", "side-kicker": "#dcfce7", "grey": "#a1a1aa", "on-grey": "#18181b",
        "diesel": "#1d4ed8", "grid": "#be185d", "solar": "#ca8a04", "on-solar": "#0a0a0a",
    }
)
GREEN = P["green"]
SERIES = {"Diesel": P["diesel"], "Electric, grid": P["grid"], "Electric, solar hub": P["solar"]}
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
.st-key-inputs_card { background: var(--card); border: 1px solid var(--card-border); border-radius: 10px; padding: 6px 16px 10px; gap: 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"] { border-bottom: 1px solid var(--card-border); padding: 6px 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"]:last-child { border-bottom: 0; }
.st-key-inputs_card p { color: var(--card-text) !important; margin: 0; font-size: 14px; }
.st-key-inputs_card .hdr { color: var(--card-sub); font-size: 13px; font-weight: 600; }
.st-key-inputs_card [data-baseweb="input"], .st-key-inputs_card [data-baseweb="input"] > div,
.st-key-inputs_card input, .st-key-inputs_card [data-testid="stNumberInputContainer"],
.st-key-inputs_card [data-testid="stNumberInputContainer"] button { background: #ffffff !important; color: #0a0a0a !important; }
.st-key-inputs_card [data-testid="stNumberInputContainer"] button svg { fill: #0a0a0a; color: #0a0a0a; }
.costbar { display: flex; height: 36px; margin-bottom: 8px; border-radius: 6px; overflow: hidden; font-size: 13px; font-weight: 600; }
.costbar .seg { display: flex; align-items: center; min-width: 0; padding: 0 12px; white-space: nowrap; overflow: hidden; }
.costbar .solar { background: var(--solar); color: var(--on-solar); }
.costbar .battery { background: var(--grey); color: var(--on-grey); }
"""
st.markdown(f"<style>{VARS}{CSS}</style>", unsafe_allow_html=True)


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


def truck_bars(values):
    """One bar per truck type: blue diesel, pink grid, yellow solar hub."""
    df = pd.DataFrame({"Truck": list(values.keys()), "kg CO₂ per trip": list(values.values())})
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Truck:N", sort=list(values.keys()), title=None),
        x=alt.X("kg CO₂ per trip:Q"),
        color=alt.Color("Truck:N", scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values())), legend=None),
        tooltip=["Truck", alt.Tooltip("kg CO₂ per trip:Q", format=",.0f")],
    ).properties(height=180)
    st.altair_chart(chart, width="stretch")


# ---------- Header and sidebar ----------
st.title("Cleaner trucks for garment exports")
st.caption(
    "CO₂ from trucking garment containers to Chattogram port: diesel truck vs. "
    "electric truck on the grid vs. electric truck charged at a solar hub."
)

with st.sidebar:
    st.markdown('<div class="side-kicker">Settings</div>', unsafe_allow_html=True)
    st.header("Route settings")
    factory = st.selectbox("Factory", FACTORIES["Factory"], index=2)
    st.selectbox("Destination", ["Chattogram port"])
    trucks_per_day = st.number_input("Trucks per day", min_value=1, max_value=5000, value=100, step=10)
    night_label = st.selectbox("Share of charging at night", ["0% (all midday)", "20%", "50%", "100%"], index=2)
    night_share = int(night_label.split("%")[0]) / 100
    st.caption("All other values are on the Inputs tab.")

tab1, tab2, tab3, tab4 = st.tabs(["Factory comparison", "Fleet switch", "Solar charging hub", "Inputs"])

# Inputs tab first, so its edited values feed every other tab
with tab4:
    st.subheader("Inputs behind every number")
    st.caption("Edit a value to update every tab.")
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
            fmt, step = FORMATS.get(row.key, ("%.2f", 0.01))
            values[row.key] = c[1].number_input(
                row.Parameter, value=float(row.Value), step=step, format=fmt,
                key=row.key, label_visibility="collapsed",
            )
            c[2].markdown(row.Unit)
            c[3].markdown(row.Source)

i = dict(values)
i["night_share"] = night_share
i["trucks_per_day"] = trucks_per_day

km = int(FACTORIES.loc[FACTORIES["Factory"] == factory, "Distance (km)"].iloc[0])
trip = co2_per_trip(km, i)

# ---------- Tab 1: Factory comparison ----------
with tab1:
    st.markdown(
        f'<div class="strip"><span><b>Route:</b> {factory} → Chattogram port</span>'
        f'<span>≈ {km} km</span><span>1 container (40 ft) per truck</span></div>',
        unsafe_allow_html=True,
    )
    litres = km * i["diesel_l_per_km"]
    kwh = km * i["kwh_per_km"] / i["charge_eff"]
    g = trip["Electric, grid"] / trip["Diesel"] - 1
    sh = trip["Electric, solar hub"] / trip["Diesel"] - 1
    cards([
        ("Diesel truck", f"{trip['Diesel']:.0f} kg CO₂", f"per trip · {litres:.0f} L diesel", None, "diesel"),
        ("Electric truck · grid", f"{trip['Electric, grid']:.0f} kg CO₂", f"per trip · {kwh:.0f} kWh", f"{g:+.0%} vs diesel", "grid"),
        ("Electric truck · solar hub", f"{trip['Electric, solar hub']:.0f} kg CO₂", "per trip · night charging from grid", f"{sh:+.0%} vs diesel", "solar"),
    ])

    st.subheader("CO₂ per trip, all factories")
    rows = [{**r, **co2_per_trip(r["Distance (km)"], i)} for r in FACTORIES.to_dict("records")]
    table_df = pd.DataFrame(rows)
    table(table_df)
    st.subheader("Selected route, by truck type")
    truck_bars(trip)

# ---------- Tab 2: Fleet switch ----------
with tab2:
    st.subheader("What if export trucks on this route switched to electric?")
    a, b = st.columns([2, 1])
    share = a.slider("Share of trucks switched to electric (%)", 0, 100, 20, step=5) / 100
    source = b.radio("Electric trucks charge from", ["Grid", "Solar hub"], index=1, horizontal=True)
    option = "Electric, grid" if source == "Grid" else "Electric, solar hub"

    switched = trucks_per_day * share
    co2_avoided_t = switched * 365 * (trip["Diesel"] - trip[option]) / 1000
    litres_saved = switched * 365 * km * i["diesel_l_per_km"]
    cost_saved_crore = litres_saved * i["diesel_price_tk"] / 1e7

    cards([
        ("CO₂ avoided per year", f"{co2_avoided_t:,.0f} t", f"at {share:.0%} switched · charged from {source.lower()}", None, "grid" if source == "Grid" else "solar"),
        ("Diesel saved per year", f"{litres_saved:,.0f} L", "fewer litres burned", None, None),
        ("Fuel cost saved per year", f"Tk {cost_saved_crore:,.1f} crore", f"diesel at Tk {i['diesel_price_tk']:.0f} per L", None, None),
    ])

    shares = list(range(0, 101, 5))
    curve = pd.DataFrame(
        {
            "Grid": [trucks_per_day * s / 100 * 365 * (trip["Diesel"] - trip["Electric, grid"]) / 1000 for s in shares],
            "Solar hub": [trucks_per_day * s / 100 * 365 * (trip["Diesel"] - trip["Electric, solar hub"]) / 1000 for s in shares],
        },
        index=pd.Index(shares, name="% of trucks switched"),
    )
    st.subheader("CO₂ avoided as more trucks switch")
    st.line_chart(curve, y_label="t CO₂ avoided per year", color=[P["grid"], P["solar"]])

# ---------- Tab 3: Solar charging hub ----------
with tab3:
    h = hub(km, i)
    per_trip_kwh = km * i["kwh_per_km"] / i["charge_eff"]
    total = h["solar_cost"] + h["battery_cost"]
    cards([
        ("Electricity needed per day", f"{h['kwh_day']:,.0f} kWh", f"{trucks_per_day} trucks × {per_trip_kwh:.0f} kWh", None, None),
        ("Solar panels needed", f"{h['solar_mw']:.1f} MW", f"at {i['solar_yield']:,.0f} kWh per kW per year", None, None),
        ("Battery for night charging", f"{h['battery_mwh']:.1f} MWh", f"{night_share:.0%} of charging at night", None, None),
        ("Build cost", f"${total:.1f} M", "solar + batteries", None, None),
        ("CO₂ avoided per year", f"{trucks_per_day * 365 * (trip['Diesel'] - trip['Electric, solar hub']) / 1000:,.0f} t", "vs. diesel trucks", None, None),
    ])

    st.subheader("Where the build cost goes")
    st.markdown(
        f'<div class="costbar"><div class="seg solar" style="flex:{h["solar_cost"]:.3f} 1 0">Solar panels · ${h["solar_cost"]:.1f} M</div>'
        f'<div class="seg battery" style="flex:{h["battery_cost"]:.3f} 1 0">Batteries · ${h["battery_cost"]:.1f} M</div></div>',
        unsafe_allow_html=True,
    )

    st.subheader("Hub size for each factory")
    hub_rows = []
    for r in FACTORIES.to_dict("records"):
        hh = hub(r["Distance (km)"], i)
        t = co2_per_trip(r["Distance (km)"], i)
        hub_rows.append(
            {
                "Factory": r["Factory"],
                "Trip (km)": r["Distance (km)"],
                "Solar (MW)": hh["solar_mw"],
                "Battery (MWh)": hh["battery_mwh"],
                "Cost ($ M)": hh["solar_cost"] + hh["battery_cost"],
                "CO₂ avoided (t per year)": trucks_per_day * 365 * (t["Diesel"] - t["Electric, solar hub"]) / 1000,
            }
        )
    table(pd.DataFrame(hub_rows), {"Solar (MW)": 1, "Battery (MWh)": 1, "Cost ($ M)": 1})

    with st.expander("Check the solar yield with NASA data"):
        if st.button("Fetch NASA POWER data for Cumilla EPZ"):
            y = nasa_solar_yield(23.45, 91.19)
            st.write(f"NASA POWER: about **{y:,.0f} kWh per kW per year** (80% system efficiency). Model uses {i['solar_yield']:,.0f}.")

