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


# ---------- Header and sidebar ----------
st.title("Cleaner trucks for garment exports")
st.caption(
    "CO2 from trucking garment containers to Chattogram port: diesel truck vs. "
    "electric truck on the grid vs. electric truck charged at a solar hub."
)

with st.sidebar:
    st.header("Route settings")
    factory = st.selectbox("Factory", FACTORIES["Factory"], index=2)
    st.selectbox("Destination", ["Chattogram port"])
    trucks_per_day = st.number_input("Trucks per day", min_value=1, max_value=5000, value=100, step=10)
    night_share = st.slider("Share of charging at night (%)", 0, 100, 50, step=10) / 100
    st.caption("Other values are on the Inputs tab.")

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
    st.info(f"**Route:** {factory} → Chattogram port · about {km} km · 1 container per truck")
    c1, c2, c3 = st.columns(3)
    c1.metric("Diesel truck", f"{trip['Diesel']:.0f} kg CO2", help="per trip")
    for col, name in [(c2, "Electric, grid"), (c3, "Electric, solar hub")]:
        change = trip[name] / trip["Diesel"] - 1
        col.metric(name, f"{trip[name]:.0f} kg CO2", f"{change:+.0%} vs diesel", delta_color="inverse")

    st.subheader("CO2 per trip, all factories")
    rows = [{**r, **co2_per_trip(r["Distance (km)"], i)} for r in FACTORIES.to_dict("records")]
    table = pd.DataFrame(rows).round(0)
    st.dataframe(table, hide_index=True, width="stretch")
    st.bar_chart(table.set_index("Factory")[["Diesel", "Electric, grid", "Electric, solar hub"]], stack=False)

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

    m1, m2, m3 = st.columns(3)
    m1.metric("CO2 avoided per year", f"{co2_avoided_t:,.0f} t")
    m2.metric("Diesel saved per year", f"{litres_saved:,.0f} L")
    m3.metric("Fuel cost saved per year", f"Tk {cost_saved_crore:,.1f} crore")

    shares = list(range(0, 101, 5))
    curve = pd.DataFrame(
        {
            "Grid": [trucks_per_day * s / 100 * 365 * (trip["Diesel"] - trip["Electric, grid"]) / 1000 for s in shares],
            "Solar hub": [trucks_per_day * s / 100 * 365 * (trip["Diesel"] - trip["Electric, solar hub"]) / 1000 for s in shares],
        },
        index=pd.Index(shares, name="% of trucks switched"),
    )
    st.caption("t CO2 avoided per year as more trucks switch")
    st.line_chart(curve)

# ---------- Tab 3: Solar charging hub ----------
with tab3:
    h = hub(km, i)
    m = st.columns(5)
    m[0].metric("Electricity per day", f"{h['kwh_day']:,.0f} kWh")
    m[1].metric("Solar panels needed", f"{h['solar_mw']:.1f} MW")
    m[2].metric("Battery for nights", f"{h['battery_mwh']:.1f} MWh")
    m[3].metric("Build cost", f"${h['solar_cost'] + h['battery_cost']:.1f} M")
    m[4].metric("CO2 avoided per year", f"{trucks_per_day * 365 * (trip['Diesel'] - trip['Electric, solar hub']) / 1000:,.0f} t")

    st.subheader("Where the build cost goes")
    st.bar_chart(
        pd.DataFrame({"Solar panels": [h["solar_cost"]], "Batteries": [h["battery_cost"]]}, index=["$ million"]),
        horizontal=True,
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
                "CO2 avoided (t per year)": trucks_per_day * 365 * (t["Diesel"] - t["Electric, solar hub"]) / 1000,
            }
        )
    st.dataframe(pd.DataFrame(hub_rows).round(1), hide_index=True, width="stretch")

    with st.expander("Check the solar yield with NASA data"):
        if st.button("Fetch NASA POWER data for Cumilla EPZ"):
            y = nasa_solar_yield(23.45, 91.19)
            st.write(f"NASA POWER: about **{y:,.0f} kWh per kW per year** (80% system efficiency). Model uses {i['solar_yield']:,.0f}.")
