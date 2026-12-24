import altair as alt
import pandas as pd
import requests
import streamlit as st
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
    ],
    columns=["key", "Parameter", "Value", "Unit", "Source"],
)

RAIL_DEFAULTS = pd.DataFrame(
    [
        ["road_km_corridor", "Road distance, Dhaka–Chattogram highway", 250, "km", "Prothom Alo (Roads and Highways Dept.)"],
        ["teu_per_truck", "Containers per truck", 2, "TEU", "Assumption: one 40 ft container"],
        ["rail_km", "Rail route, Chattogram–Kamalapur", 325, "km", "Financial Express"],
        ["rail_diesel_per_train", "Diesel per loaded container train", 1030, "L per trip", "Financial Express (estimate)"],
        ["teu_per_train", "Containers per train", 62, "TEU", "TBS, Chittagong Port Authority"],
        ["port_teu_year", "Chattogram port containers per year", 3518841, "TEU", "Chittagong Port Authority, FY2025-26"],
        ["rail_share_now", "Rail share of port containers now", 0.027, "share", "National Port Strategy 2026 (2024 figure)"],
        ["trains_now", "Container trains running per day", 4, "trains (both ways)", "Daily Star: about 2 pairs on most days"],
        ["kamalapur_cap", "Kamalapur ICD capacity", 100000, "TEU per year", "Financial Express: 90,000–100,000"],
        ["dhirasram_cap", "Planned Dhirasram ICD capacity", 500000, "TEU per year", "Logistics Cluster / Bangladesh Railway"],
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
        "diesel": "#93c5fd", "grid": "#f9a8d4", "solar": "#fde047", "rail": "#5eead4", "on-solar": "#0a0a0a",
    }
    if IS_DARK else
    {  # light mode: dark green, white cards with dark text
        "green": "#15803d", "green-strong": "#15803d", "on-green": "#ffffff",
        "card": "#ffffff", "card-border": "#e4e4e7", "card-text": "#18181b", "card-sub": "#52525b",
        "hl": "#f0fdf4", "hl-border": "#15803d", "hl-label": "#14532d", "note": "#15803d",
        "side-label": "#ffffff", "side-kicker": "#dcfce7", "grey": "#a1a1aa", "on-grey": "#18181b",
        "diesel": "#1d4ed8", "grid": "#be185d", "solar": "#ca8a04", "rail": "#0f766e", "on-solar": "#0a0a0a",
    }
)
GREEN = P["green"]
SERIES = {"Diesel": P["diesel"], "Electric, grid": P["grid"], "Electric, solar hub": P["solar"],
          "Diesel truck": P["diesel"], "Electric truck, grid": P["grid"],
          "Electric truck, solar hub": P["solar"], "Diesel train": P["rail"]}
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
.st-key-inputs_card, .st-key-inputs_card_rail { background: var(--card); border: 1px solid var(--card-border); border-radius: 10px; padding: 6px 16px 10px; gap: 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"], .st-key-inputs_card_rail [data-testid="stHorizontalBlock"] { border-bottom: 1px solid var(--card-border); padding: 6px 0; }
.st-key-inputs_card [data-testid="stHorizontalBlock"]:last-child, .st-key-inputs_card_rail [data-testid="stHorizontalBlock"]:last-child { border-bottom: 0; }
.st-key-inputs_card p, .st-key-inputs_card_rail p { color: var(--card-text) !important; margin: 0; font-size: 14px; }
.st-key-inputs_card .hdr, .st-key-inputs_card_rail .hdr { color: var(--card-sub); font-size: 13px; font-weight: 600; }
.st-key-inputs_card [data-baseweb="input"], .st-key-inputs_card [data-baseweb="input"] > div,
.st-key-inputs_card input, .st-key-inputs_card [data-testid="stNumberInputContainer"],
.st-key-inputs_card [data-testid="stNumberInputContainer"] button,
.st-key-inputs_card_rail [data-baseweb="input"], .st-key-inputs_card_rail [data-baseweb="input"] > div,
.st-key-inputs_card_rail input, .st-key-inputs_card_rail [data-testid="stNumberInputContainer"],
.st-key-inputs_card_rail [data-testid="stNumberInputContainer"] button { background: #ffffff !important; color: #0a0a0a !important; }
.st-key-inputs_card [data-testid="stNumberInputContainer"] button svg, .st-key-inputs_card_rail [data-testid="stNumberInputContainer"] button svg { fill: #0a0a0a; color: #0a0a0a; }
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


# ---------- Header and sidebar ----------
st.title("Cleaner trucks for garment exports")
st.caption(
    "CO₂ from moving garment containers to Chattogram port: diesel truck vs. electric truck "
    "on the grid vs. electric truck charged at a solar hub, and what shifting containers to rail would change."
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
    st.button("Sync theme", key="theme_sync")  # hidden; pressed by the theme watcher below

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Factory comparison", "Fleet switch", "Solar charging hub", "Road vs rail", "Inputs"])

# Inputs tab first, so its edited values feed every other tab
with tab5:
    st.subheader("Inputs behind every number")
    st.caption("Edit a value to update every tab.")
    FORMATS = {"solar_yield": ("%.0f", 10.0), "solar_cost_per_kw": ("%.0f", 10.0),
               "battery_cost_per_kwh": ("%.0f", 5.0), "diesel_price_tk": ("%.0f", 1.0),
               "grid_co2_per_kwh": ("%.3f", 0.005)}
    FORMATS.update({"road_km_corridor": ("%.0f", 5.0), "teu_per_truck": ("%.0f", 1.0),
                    "rail_km": ("%.0f", 5.0), "rail_diesel_per_train": ("%.0f", 10.0),
                    "teu_per_train": ("%.0f", 1.0), "port_teu_year": ("%.0f", 10000.0),
                    "rail_share_now": ("%.3f", 0.001), "trains_now": ("%.0f", 1.0),
                    "kamalapur_cap": ("%.0f", 10000.0), "dhirasram_cap": ("%.0f", 10000.0)})
    values = {}

    def input_rows(df, key):
        with st.container(key=key):
            widths = [3, 1.4, 1.6, 2.6]
            hdr = st.columns(widths, vertical_alignment="center")
            for col, name in zip(hdr, ["Parameter", "Value", "Unit", "Source"]):
                col.markdown(f'<span class="hdr">{name}</span>', unsafe_allow_html=True)
            for row in df.itertuples():
                c = st.columns(widths, vertical_alignment="center")
                c[0].markdown(row.Parameter)
                fmt, step = FORMATS.get(row.key, ("%.2f", 0.01))
                values[row.key] = c[1].number_input(
                    row.Parameter, value=float(row.Value), step=step, format=fmt,
                    key=row.key, label_visibility="collapsed",
                )
                c[2].markdown(row.Unit)
                c[3].markdown(row.Source)

    st.markdown("**Trucks and solar**")
    input_rows(DEFAULTS, "inputs_card")
    st.markdown("**Road vs rail**")
    input_rows(RAIL_DEFAULTS, "inputs_card_rail")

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

# ---------- Tab 4: Road vs rail ----------
with tab4:
    st.markdown(
        f'<div class="strip"><span><b>Corridor:</b> Dhaka ↔ Chattogram port</span>'
        f'<span>Road ≈ {i["road_km_corridor"]:.0f} km</span>'
        f'<span>Rail ≈ {i["rail_km"]:.0f} km (to Kamalapur ICD)</span></div>',
        unsafe_allow_html=True,
    )
    road_l_teu = i["road_km_corridor"] * i["diesel_l_per_km"] / i["teu_per_truck"]
    rail_l_teu = i["rail_diesel_per_train"] / i["teu_per_train"]
    grid_teu = i["road_km_corridor"] * i["kwh_per_km"] / i["charge_eff"] * i["grid_co2_per_kwh"] / i["teu_per_truck"]
    per_teu = {
        "Diesel truck": road_l_teu * i["co2_per_litre"],
        "Electric truck, grid": grid_teu,
        "Electric truck, solar hub": grid_teu * i["night_share"],
        "Diesel train": rail_l_teu * i["co2_per_litre"],
    }
    vs = lambda k: per_teu[k] / per_teu["Diesel truck"] - 1
    cards([
        ("Diesel truck", f"{per_teu['Diesel truck']:.0f} kg CO₂", f"per container (TEU) · {road_l_teu:.0f} L diesel", None, "diesel"),
        ("Diesel train", f"{per_teu['Diesel train']:.0f} kg CO₂", f"per TEU · {rail_l_teu:.1f} L diesel", f"{vs('Diesel train'):+.0%} vs diesel truck", "rail"),
        ("Electric truck · solar hub", f"{per_teu['Electric truck, solar hub']:.0f} kg CO₂", "per TEU · night charging from grid", f"{vs('Electric truck, solar hub'):+.0%} vs diesel truck", "solar"),
    ])
    st.subheader("CO₂ per container on the Dhaka–Chattogram corridor")
    truck_bars(per_teu, "kg CO₂ per TEU")

    st.subheader("What if more port containers moved by rail?")
    now = round(float(i["rail_share_now"]), 3)
    options = sorted({now, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30})
    share = st.select_slider(
        "Rail share of Chattogram port containers (government targets: 10%, then 30%)",
        options=options, value=0.10 if 0.10 in options else options[-1],
        format_func=lambda x: f"{x:.1%} (today)" if x == now else f"{x:.0%}",
    )
    port = i["port_teu_year"]
    rail_teu = port * share
    extra = port * max(share - now, 0)
    trains_day = rail_teu / 365 / i["teu_per_train"]
    cards([
        ("Trucks off the highway", f"{extra / i['teu_per_truck'] / 365:,.0f} / day", f"{extra:,.0f} more TEU a year by rail", None, None),
        ("CO₂ saved per year", f"{extra * (per_teu['Diesel truck'] - per_teu['Diesel train']) / 1000:,.0f} t", "vs. the same containers by diesel truck", None, "rail"),
        ("Diesel saved per year", f"{extra * (road_l_teu - rail_l_teu) / 1e6:,.1f} M L", f"≈ Tk {extra * (road_l_teu - rail_l_teu) * i['diesel_price_tk'] / 1e7:,.0f} crore at today's price", None, None),
        ("Container trains needed", f"{trains_day:,.1f} / day", f"≈ {i['trains_now']:.0f} run today · {trains_day / max(i['trains_now'], 1):.1f}×", None, None),
    ])

    st.subheader("Can the rail depots in Dhaka handle it?")
    kam, dhi = i["kamalapur_cap"], i["dhirasram_cap"]
    if rail_teu <= kam:
        verdict = "Kamalapur ICD can handle this on its own."
    elif rail_teu <= kam + dhi:
        verdict = "Too much for Kamalapur ICD alone: this needs the planned Dhirasram ICD."
    else:
        verdict = "Beyond Kamalapur and Dhirasram together: more depot capacity would be needed."
    table(pd.DataFrame({
        "Rail container depot capacity": ["Needed at this rail share", "Kamalapur ICD (today)", "Kamalapur + planned Dhirasram ICD"],
        "TEU per year": [rail_teu, kam, kam + dhi],
    }))
    st.markdown(f"**{verdict}**")
    st.caption(
        "Assumes each extra rail container replaces one full road trip on the corridor. "
        "Short truck trips to and from the rail depots are not counted, so the real saving is slightly lower."
    )

