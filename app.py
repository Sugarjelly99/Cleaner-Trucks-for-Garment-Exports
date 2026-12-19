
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



# ---------- Look (matches the wireframes) ----------
GREEN = "#15803d"
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: Inter, system-ui, sans-serif; }
.stApp { background: #f4f4f5; }
[data-testid="stSidebar"] { background-color: #15803d; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #ffffff !important; }
[data-testid="stSidebar"] .side-kicker { color: #dcfce7; font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
h1 { font-size: 30px !important; font-weight: 700 !important; letter-spacing: -0.01em; padding-bottom: 4px !important; }
h3 { font-size: 17px !important; font-weight: 600 !important; padding-top: 12px !important; }
.block-container { padding-top: 2.5rem; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #f0fdf4 !important; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; margin: 4px 0 8px; }
.card { background: #fff; border: 1px solid #e4e4e7; border-radius: 10px; padding: 18px; display: flex; flex-direction: column; gap: 6px; }
.card.hl { background: #f0fdf4; border: 2px solid #15803d; padding: 17px; }
.card .lab { font-size: 13px; font-weight: 600; color: #52525b; }
.card.hl .lab { color: #14532d; }
.card .big { font-size: 28px; font-weight: 700; color: #18181b; line-height: 1.2; }
.card .sub { font-size: 13px; color: #52525b; }
.card .note { font-size: 12px; font-weight: 600; color: #15803d; }
.strip { background: #fff; border: 1px solid #e4e4e7; border-radius: 10px; padding: 14px 18px; font-size: 14px; color: #3f3f46; display: flex; flex-wrap: wrap; gap: 8px 24px; margin-bottom: 8px; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { background: #fff; border-radius: 10px; }
.costbar { display: flex; height: 36px; border-radius: 6px; overflow: hidden; font-size: 13px; font-weight: 600; }
.costbar div { display: flex; align-items: center; padding: 0 12px; white-space: nowrap; overflow: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


def cards(items):
    """items: list of (label, big, sub, note, highlight)"""
    html = ""
    for label, big, sub, note, hl in items:
        n = f'<div class="note">{note}</div>' if note else ""
        html += f'<div class="card{" hl" if hl else ""}"><div class="lab">{label}</div><div class="big">{big}</div><div class="sub">{sub}</div>{n}</div>'
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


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
    edited = st.data_editor(
        DEFAULTS.drop(columns="key"),
        disabled=["Parameter", "Unit", "Source"],
        hide_index=True,
        width="stretch",
    )

i = dict(zip(DEFAULTS["key"], edited["Value"]))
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
        ("Diesel truck", f"{trip['Diesel']:.0f} kg CO₂", f"per trip · {litres:.0f} L diesel", None, False),
        ("Electric truck · grid", f"{trip['Electric, grid']:.0f} kg CO₂", f"per trip · {kwh:.0f} kWh", f"{g:+.0%} vs diesel", False),
        ("Electric truck · solar hub", f"{trip['Electric, solar hub']:.0f} kg CO₂", "per trip · night charging from grid", f"{sh:+.0%} vs diesel", True),
    ])

    st.subheader("CO₂ per trip, all factories")
    rows = [{**r, **co2_per_trip(r["Distance (km)"], i)} for r in FACTORIES.to_dict("records")]
    table = pd.DataFrame(rows).round(0)
    st.dataframe(table, hide_index=True, width="stretch")
    st.subheader("Selected route, by truck type")
    st.bar_chart(
        pd.DataFrame({"kg CO₂ per trip": list(trip.values())}, index=list(trip.keys())),
        horizontal=True, color=GREEN,
    )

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
        ("CO₂ avoided per year", f"{co2_avoided_t:,.0f} t", f"at {share:.0%} switched", None, True),
        ("Diesel saved per year", f"{litres_saved:,.0f} L", "fewer litres burned", None, False),
        ("Fuel cost saved per year", f"Tk {cost_saved_crore:,.1f} crore", f"diesel at Tk {i['diesel_price_tk']:.0f} per L", None, False),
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
    st.line_chart(curve, y_label="t CO₂ avoided per year", color=["#a1a1aa", GREEN])

# ---------- Tab 3: Solar charging hub ----------
with tab3:
    h = hub(km, i)
    per_trip_kwh = km * i["kwh_per_km"] / i["charge_eff"]
    total = h["solar_cost"] + h["battery_cost"]
    cards([
        ("Electricity needed per day", f"{h['kwh_day']:,.0f} kWh", f"{trucks_per_day} trucks × {per_trip_kwh:.0f} kWh", None, False),
        ("Solar panels needed", f"{h['solar_mw']:.1f} MW", f"at {i['solar_yield']:,.0f} kWh per kW per year", None, True),
        ("Battery for night charging", f"{h['battery_mwh']:.1f} MWh", f"{night_share:.0%} of charging at night", None, False),
        ("Build cost", f"${total:.1f} M", "solar + batteries", None, False),
        ("CO₂ avoided per year", f"{trucks_per_day * 365 * (trip['Diesel'] - trip['Electric, solar hub']) / 1000:,.0f} t", "vs. diesel trucks", None, False),
    ])

    st.subheader("Where the build cost goes")
    sp = h["solar_cost"] / total * 100 if total else 100
    st.markdown(
        f'<div class="costbar"><div style="width:{sp:.0f}%;background:{GREEN};color:#fff">Solar panels · ${h["solar_cost"]:.1f} M</div>'
        f'<div style="width:{100 - sp:.0f}%;background:#a1a1aa;color:#18181b">Batteries · ${h["battery_cost"]:.1f} M</div></div>',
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
    hub_df = pd.DataFrame(hub_rows).round(1)
    hub_df["CO₂ avoided (t per year)"] = hub_df["CO₂ avoided (t per year)"].round(0).astype(int)
    st.dataframe(hub_df, hide_index=True, width="stretch")

    with st.expander("Check the solar yield with NASA data"):
        if st.button("Fetch NASA POWER data for Cumilla EPZ"):
            y = nasa_solar_yield(23.45, 91.19)
            st.write(f"NASA POWER: about **{y:,.0f} kWh per kW per year** (80% system efficiency). Model uses {i['solar_yield']:,.0f}.")
