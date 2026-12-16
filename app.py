"""UC-077 Smart Disaster Management dashboard.
Run: python -m streamlit run app.py

The river CSV is loaded from datasets/river_levels_demo.csv.
Use verified official data for real-world decisions; this is a research prototype.
"""
from pathlib import Path
import sqlite3

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

ROOT = Path(__file__).parent
DATA = ROOT / "datasets"

st.set_page_config(
    page_title="Disaster Response Hub",
    page_icon="🛟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#081321 0%,#0c1c2e 55%,#10283a 100%); color:#eef5fb;}
[data-testid="stSidebar"] {background:#0b1725; border-right:1px solid #20374b;}
h1,h2,h3 {font-family:'Manrope',sans-serif; color:#f4f8fc;}
.metric-card {background:#12263a;border:1px solid #29465d;border-radius:16px;padding:17px 19px;}
.metric-label {font-size:.82rem;color:#a9c0d1;}
.metric-value {font-size:1.7rem;font-weight:800;color:#f4f8fc;}
.metric-note {font-size:.78rem;color:#76d6c1;}
.section-note {color:#a9c0d1;font-size:.92rem;}
div[data-testid="stMetric"] {background:#12263a;border:1px solid #29465d;padding:14px 16px;border-radius:14px;}
.stButton>button {border-radius:10px;border:1px solid #3c7892;background:#1b5268;color:white;font-weight:700;}
.stButton>button:hover {background:#246b82;border-color:#65bfd0;color:white;}
div[data-testid="stDataFrame"] {border:1px solid #29465d;border-radius:12px;overflow:hidden;}
</style>
""", unsafe_allow_html=True)


# ---------- Dataset loading and column cleanup ----------
@st.cache_data(show_spinner="Loading dataset...")
def read_csv_file(path_string, modified_time):
    return pd.read_csv(path_string, low_memory=False)


def read_demo(filename):
    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    return read_csv_file(str(path), path.stat().st_mtime)


def clean_column_names(df):
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df

@st.cache_data(show_spinner="Processing river data...")
def normalize_river(df):
    df = clean_column_names(df)
    # Match headers without depending on capitalization or extra spaces.
    lookup = {str(c).strip().lower(): c for c in df.columns}
    aliases = {
        "station": ["station"],
        "time": ["parsed_time", "time", "date", "datetime", "data acquisition time"],
        "water_level_m": [
            "river water level telemetry hourly (meter)",
            "river water", "water_level_m", "water level", "water_level"
        ],
        "district": ["district"],
        "river": ["river"],
        "mean_sea_level": ["meansealevel", "mean sea level", "mean_sea_level"],
        "lat": ["latitude", "lat"],
        "lon": ["longitude", "logitude", "longtitude", "lon"],
        "year": ["year"],
    }
    rename = {}
    for standard, candidates in aliases.items():
        for candidate in candidates:
            if candidate in lookup:
                rename[lookup[candidate]] = standard
                break
    df = df.rename(columns=rename)

    required = ["station", "time", "water_level_m", "district", "lat", "lon"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"River CSV is missing {missing}. Found columns: {list(df.columns)}"
        )

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for col in ["water_level_m", "lat", "lon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove invalid coordinates and invalid readings before plotting/analysis.
    df = df.dropna(subset=["station", "time", "water_level_m", "lat", "lon"])
    df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]
    # Keep only the latest 3000 observations
    df = df.sort_values("time")

    if len(df) > 3000:
        df = df.tail(3000).copy()

    return df

@st.cache_data(show_spinner="Processing rainfall data...")
def normalize_rainfall(df):
    df = clean_column_names(df)
    lookup = {str(c).strip().lower(): c for c in df.columns}
    aliases = {
        "date": ["date", "time", "parsed_time", "data acquisition time"],
        "rain_mm": ["rain_mm", "rainfall", "rainfall_mm", "telemetry hourly rainfall (mm)"],
        "district": ["district"],
    }
    rename = {}
    for standard, candidates in aliases.items():
        for candidate in candidates:
            if candidate in lookup:
                rename[lookup[candidate]] = standard
                break
    df = df.rename(columns=rename)
    if len(df) > 5000:
        df = df.tail(5000).copy()

    return df



def editable_dataset(label, filename):
    # Load the existing CSV from datasets folder
    default = read_demo(filename)

    source = "Included dataset"

    try:
        if label == "river levels":
            selected = normalize_river(default)
            source = "Andhra Pradesh river dataset"

        elif label == "rainfall":
            selected = normalize_rainfall(default)
            source = "Rainfall dataset"

        else:
            selected = default

    except Exception as exc:
        st.error(f"Error loading {label} dataset: {exc}")
        st.stop()

    return selected, source



def metric_card(label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def distance_matrix(a, b):
    required = {"lat", "lon"}
    if not required.issubset(a.columns) or not required.issubset(b.columns):
        raise ValueError("Both location tables must contain lat and lon columns.")
    la1, lo1 = np.radians(a[["lat", "lon"]].values.astype(float)).T
    la2, lo2 = np.radians(b[["lat", "lon"]].values.astype(float)).T
    h = (
        np.sin((la2 - la1[:, None]) / 2) ** 2
        + np.cos(la1[:, None]) * np.cos(la2)
        * np.sin((lo2 - lo1[:, None]) / 2) ** 2
    )
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))



def show_experiment(name, Q, const, labels, feasible):

    # Keep results between Streamlit reruns
    results = st.session_state.setdefault("results", {})

    with st.expander("Quantum optimization details", expanded=True):

        st.caption(
            "QAOA is simulated on a classical computer. "
            "It is not a live quantum computer."
        )

        # Display the actual QUBO formulation passed to the QAOA solver.
        st.markdown("### QUBO formulation")
        st.latex(r"E(x) = x^T Q x + C, \\qquad x_i \\in \\{0,1\\}")
        st.write(
            "Each binary variable represents whether the corresponding "
            "option is selected (1) or not selected (0). The Q matrix "
            "contains the objective costs and penalty terms."
        )
        st.caption(
            f"Decision variables: {len(labels)} • "
            f"Q matrix size: {Q.shape[0]} × {Q.shape[1]} • "
            f"Constant term C: {float(const):.4f}"
        )
        qubo_frame = pd.DataFrame(
            np.asarray(Q, dtype=float),
            index=[str(label) for label in labels],
            columns=[str(label) for label in labels],
        )
        st.markdown("**QUBO matrix (actual values used by this run)**")
        st.dataframe(
            qubo_frame.style.format("{:.3f}"),
            use_container_width=True,
        )
        with st.expander("Understand the QUBO variables and terms"):
            variable_rows = pd.DataFrame({
                "Binary variable": [f"x{i}" for i in range(len(labels))],
                "Option": [str(label) for label in labels],
                "Meaning": [
                    f"1 = select {label}; 0 = do not select {label}"
                    for label in labels
                ],
            })
            st.dataframe(variable_rows, use_container_width=True, hide_index=True)
            st.markdown(
                "- **Diagonal entries:** individual selection costs and penalties.\n"
                "- **Off-diagonal entries:** interaction penalties between pairs of choices.\n"
                "- **Constant C:** fixed term added to the QUBO objective.\n"
                "- **Goal:** find the binary combination with the lowest objective "
                "while satisfying the selection constraint."
            )

        p = st.slider(
            "QAOA layers", 1, 3, 1, key=f"{name}_p"
        )

        shots = st.slider(
            "Measurement samples",
            128, 2048, 512,
            key=f"{name}_shots"
        )

        if st.button(
            "Compare QAOA with exact solver",
            key=f"{name}_run"
        ):

            with st.spinner("Running optimization..."):

                try:
                    q = core.qaoa(
                        Q, const, p=p, shots=shots, iters=80
                    )

                    exact = core.exact(Q, const)

                    rows = []

                    for method, result in [
                        ("QAOA simulator", q),
                        ("Classical exact", exact)
                    ]:

                        rows.append({
                            "Method": method,
                            "Objective": round(result["energy"], 4),
                            "Time (s)": round(result["time"], 4),
                            "Feasible": bool(feasible(result["x"])),
                            "Selected": ", ".join(
                                str(x)
                                for x, bit in zip(labels, result["x"])
                                if bit
                            ),
                        })

                    # Save all results in session state
                    results[name] = pd.DataFrame(rows)

                    st.session_state[f"{name}_p_optimal"] = q["p_optimal"]

                    st.session_state[f"{name}_circuit"] = str(
                        q["circuit"].draw("text", fold=90)
                    )

                    st.success("Optimization comparison completed!")

                except Exception as exc:
                    st.error(f"Optimization failed: {exc}")

        # Display saved results outside the button condition
        if name in results:

            st.markdown("### Quantum vs Classical Performance")

            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**Objective value**")
                st.bar_chart(
                    results[name].set_index("Method")[["Objective"]]
                )

            with c2:
                st.markdown("**Execution time (seconds)**")
                st.bar_chart(
                    results[name].set_index("Method")[["Time (s)"]]
                )

            st.markdown("### Comparison Results")
            st.dataframe(
                results[name],
                use_container_width=True,
                hide_index=True
            )

            # Show QAOA probability
            probability = st.session_state.get(
                f"{name}_p_optimal"
            )

            if probability is not None:
                st.metric(
                    "QAOA probability of an optimum",
                    f"{probability:.1%}"
                )

            # Show quantum circuit
            circuit = st.session_state.get(
                f"{name}_circuit"
            )

            if circuit:
                st.markdown("### QAOA Circuit")
                st.code(circuit, language="text")



# ---------- Load datasets ----------

try:
    zones_default = read_demo("zones_demo.csv")
    shelters_default = read_demo("shelters_demo.csv")
    warehouses_default = read_demo("warehouses_demo.csv")
    roads_default = read_demo("roads_demo.csv")
    rain, rain_source = editable_dataset("rainfall", "rainfall_demo.csv")
    river, river_source = editable_dataset("river levels", "river_levels_demo.csv")
except Exception as exc:
    st.error(f"Dataset loading failed: {exc}")
    st.stop()

# Normalize the planning datasets' common coordinate columns.
def normalize_locations(df):
    df = clean_column_names(df)
    rename = {}
    for col in df.columns:
        low = col.lower()
        if low in ("latitude", "lat"):
            rename[col] = "lat"
        elif low in ("longitude", "logitude", "lon"):
            rename[col] = "lon"
    return df.rename(columns=rename)


zones = normalize_locations(zones_default)
shelters = normalize_locations(shelters_default)
warehouses = normalize_locations(warehouses_default)
roads = clean_column_names(roads_default)

results = st.session_state.setdefault("results", {})

pages = [
    "Overview", "Disaster data", "Risk assessment", "Resources",
    "Shelters", "Evacuation", "Incident register", "Reports"
]
with st.sidebar:
    st.markdown("## 🌊 Disaster Response Hub")
    st.caption("SMART DISASTER MANAGEMENT")
    page = st.radio("WORKSPACE", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("**Data mode**")
    st.success("Included datasets loaded")
    st.caption(f"Rainfall: {rain_source}")
    st.caption(f"River: {river_source}")
    st.divider()
    st.caption("Research prototype • Not an official alert system")


# ---------- Overview ----------

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("DISASTER TYPES", "19", "Risk indicators available")
    with c2:
        metric_card("ZONES", str(len(zones)), "Planning locations")
    with c3:
        metric_card("SHELTERS", str(len(shelters)), "Capacity records")
    with c4:
        metric_card("RIVER RECORDS", f"{len(river):,}", "Loaded AP river observations")

    st.subheader("Command overview")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Rainfall observations")
        if {"date", "rain_mm"}.issubset(rain.columns):
            rain_view = rain.copy()
            rain_view["date"] = pd.to_datetime(rain_view["date"], errors="coerce")
            rain_view["rain_mm"] = pd.to_numeric(rain_view["rain_mm"], errors="coerce")
            rain_view = rain_view.dropna(subset=["date", "rain_mm"])
            if "district" in rain_view.columns:
                chart = rain_view.groupby(["date", "district"], as_index=False)["rain_mm"].mean()
                chart = chart.pivot(index="date", columns="district", values="rain_mm")
                st.line_chart(chart)
            else:
                st.line_chart(rain_view.set_index("date")["rain_mm"])
        else:
            st.warning("Rainfall chart needs date/time and rainfall value columns.")

        st.markdown("#### River water-level trend")
        river_chart = river[
            ["time", "water_level_m", "district"]
        ].copy()

        river_chart = river_chart.sort_values("time").tail(500)
        river_chart = river_chart.groupby(
            [pd.Grouper(key="time", freq="D"), "district"], as_index=False
        )["water_level_m"].mean()
        if not river_chart.empty:
            chart = river_chart.pivot(
                index="time", columns="district", values="water_level_m"
            )
            st.line_chart(chart)
    with right:
        st.markdown("#### Included dataset library")
        library = pd.DataFrame([
            ["Rainfall", "rainfall_demo.csv", len(rain), rain_source],
            ["River levels", "river_levels_demo.csv", len(river), river_source],
            ["Zones", "zones_demo.csv", len(zones), "Planning locations"],
            ["Shelters", "shelters_demo.csv", len(shelters), "Capacity and coordinates"],
            ["Warehouses", "warehouses_demo.csv", len(warehouses), "Relief stock"],
            ["Roads", "roads_demo.csv", len(roads), "Sample travel-time network"],
        ], columns=["Dataset", "File", "Rows", "Source"])
        st.dataframe(library, hide_index=True, use_container_width=True)
    st.info(
        "River and rainfall observations are displayed from the loaded CSVs. "
        "Shelter, warehouse and road planning records remain separate datasets. "
        "Verify official data before operational use."
    )


# ---------- Disaster data ----------

elif page == "Disaster data":
    st.subheader("Preloaded datasets")
    st.markdown(
        '<p class="section-note">View the loaded data. Rainfall and river CSVs can be replaced using the optional upload controls in the sidebar area.</p>',
        unsafe_allow_html=True,
    )
    tab1, tab2, tab3 = st.tabs(["Rainfall", "River levels", "Other planning data"])
    with tab1:
        st.subheader("Rainfall dataset")
        st.caption(f"Source: {rain_source}")
        st.dataframe(rain.head(500), use_container_width=True, height=420)
        st.download_button(
            "Download rainfall CSV", rain.to_csv(index=False),
            "rainfall_data.csv", "text/csv"
        )
    with tab2:
        st.subheader("Andhra Pradesh river levels")
        st.caption(f"Source: {river_source} • {len(river):,} valid records")
        st.dataframe(river.head(500), use_container_width=True, height=350)

        st.markdown("#### River station map")
        # 722k hourly rows should not become 722k map markers.
        # Show one latest valid coordinate per station instead.
        station_points = (
            river.sort_values("time")
            .drop_duplicates(subset=["station"], keep="last")
            .copy()
        )
        st.write("Total valid river records:", len(river))
        st.write("Unique stations:", river["station"].nunique())
        st.write("Unique coordinates:", river[["lat", "lon"]].drop_duplicates().shape[0])
        if len(station_points) > 1500:
            station_points = station_points.sample(1500, random_state=42)
        if not station_points.empty:
            center = [
                float(station_points["lat"].mean()),
                float(station_points["lon"].mean()),
            ]
            river_map = folium.Map(
                location=center, zoom_start=7, tiles="OpenStreetMap"
            )
            for _, row in station_points.iterrows():
                folium.CircleMarker(
                    location=[float(row["lat"]), float(row["lon"])],
                    radius=5,
                    color="blue",
                    fill=True,
                    fill_opacity=0.75,
                    tooltip=f'{row["station"]} — {row["district"]}',
                    popup=(
                        f'<b>{row["station"]}</b><br>'
                        f'District: {row["district"]}<br>'
                        f'River: {row.get("river", "N/A")}<br>'
                        f'Water level: {row["water_level_m"]} m<br>'
                        f'Time: {row["time"]}'
                    ),
                ).add_to(river_map)
            st_folium(
                river_map, height=500, use_container_width=True,
                key="river_station_map"
            )
        else:
            st.warning("No valid station coordinates are available for the map.")
        st.download_button(
            "Download river CSV", river.to_csv(index=False),
            "river_data.csv", "text/csv"
        )
    with tab3:
        st.subheader("Other planning data")
        st.markdown("#### Zones")
        st.dataframe(zones, use_container_width=True)
        st.markdown("#### Shelters")
        st.dataframe(shelters, use_container_width=True)
        st.markdown("#### Warehouses")
        st.dataframe(warehouses, use_container_width=True)
        st.markdown("#### Roads")
        st.dataframe(roads, use_container_width=True)


# ---------- Risk assessment ----------

elif page == "Risk assessment":
    st.subheader("Hazard risk assessment")
    st.markdown(
        '<p class="section-note">Thresholds are illustrative. Confirm official thresholds before operational use.</p>',
        unsafe_allow_html=True,
    )
    
    hazard = st.selectbox("Hazard type", list(core.HAZARDS.keys()))
    indicator, thresholds, higher = core.HAZARDS[hazard]

    # Automatically calculate river rise from uploaded dataset
    if indicator.lower().startswith("river rise"):
        time_candidates = [
            "parsed_time", "time", "datetime", "timestamp",
            "date_time", "date", "data_acquisition_time"
        ]
        time_col = next(
            (c for c in time_candidates if c in river.columns), None
        )

        if time_col is None or "water_level_m" not in river.columns:
            st.warning(
                "Insufficient data: river dataset needs a timestamp "
                "and water_level_m column."
            )
            level = None
            value = None

        else:
            river_data = river.copy()
            river_data[time_col] = pd.to_datetime(
                river_data[time_col], errors="coerce"
            )
            river_data["water_level_m"] = pd.to_numeric(
                river_data["water_level_m"], errors="coerce"
            )

            river_data = river_data.dropna(
                subset=[time_col, "water_level_m"]
            )

            # Compare readings from the same station
            group_cols = [
                c for c in ["station", "district", "river"]
                if c in river_data.columns
            ]

            if not group_cols:
                river_data["_group"] = "All stations"
                group_cols = ["_group"]

            rises = []

            for _, group in river_data.groupby(
                group_cols, dropna=False
            ):
                group = group.sort_values(time_col)

                latest = group.iloc[-1]
                latest_time = latest[time_col]
                target_time = latest_time - pd.Timedelta(hours=24)

                # Find a reading close to 24 hours earlier
                previous = group[
                    (group[time_col] < latest_time) &
                    (
                        (group[time_col] - target_time).abs()
                        <= pd.Timedelta(hours=2)
                    )
                ]

                if not previous.empty:
                    earlier = previous.iloc[
                        (previous[time_col] - target_time)
                        .abs().argmin()
                    ]

                    rise = (
                        latest["water_level_m"]
                        - earlier["water_level_m"]
                    )
                    rises.append(float(rise))

            if rises:
                # Highest rise represents the worst observed station
                value = max(rises)
                level = core.classify(hazard, value)

                st.metric(
                    "Automatically calculated river rise (24 hours)",
                    f"{value:.2f} m"
                )
                st.caption(
                    f"Based on uploaded river dataset. "
                    f"Stations analyzed: {len(rises)}"
                )
            else:
                st.warning(
                    "Insufficient data: no matching 24-hour "
                    "river readings found."
                )
                value = None
                level = None

    else:
        value = st.number_input(
            indicator,
            value=float(thresholds[0]),
            format="%.2f"
        )
        level = core.classify(hazard, value)

    if level is not None:
        color = {
            "Low": "#63c7a5",
            "Moderate": "#e6c66a",
            "High": "#f39a55",
            "Severe": "#f06d72"
        }[level]

        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">ASSESSED RISK LEVEL</div>'
            f'<div class="metric-value" style="color:{color}">'
            f'{level.upper()}</div>'
            f'<div class="metric-note">Indicator: {indicator}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.write(
            f"Illustrative thresholds: {thresholds}. "
            f"{'Higher' if higher else 'Lower'} values are treated as worse."
        )


    with st.expander("Analyze rainfall dataset by district"):
        if {"district", "date", "rain_mm"}.issubset(rain.columns):
            daily = rain.copy()
            daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
            daily["rain_mm"] = pd.to_numeric(daily["rain_mm"], errors="coerce")
            daily = daily.dropna(subset=["district", "date", "rain_mm"])
            daily = daily.groupby(["district", "date"], as_index=False)["rain_mm"].sum()
            risk = daily.groupby("district", as_index=False)["rain_mm"].max()
            risk = risk.rename(columns={"rain_mm": "maximum_daily_rain_mm"})
            risk["risk"] = risk["maximum_daily_rain_mm"].apply(
                lambda x: core.classify("Severe rainfall", float(x))
            )
            st.dataframe(risk, use_container_width=True, hide_index=True)
            results["rainfall_risk"] = risk
        else:
            st.warning("Rainfall CSV needs district, date/time and rain_mm columns.")

    with st.expander("Analyze river water levels by district"):
        river_risk = river.groupby("district", as_index=False).agg(
            maximum_water_level_m=("water_level_m", "max"),
            average_water_level_m=("water_level_m", "mean"),
            observations=("water_level_m", "count"),
        )
        st.dataframe(river_risk, use_container_width=True, hide_index=True)
        results["river_level_summary"] = river_risk


# ---------- Resources ----------

elif page == "Resources":
    st.subheader("Relief resource allocation")
    st.caption(
        "Uses warehouse stock, zone demand and straight-line distance. "
        "This module uses the planning CSVs, not the river-level CSV."
    )
    st.dataframe(zones, use_container_width=True, hide_index=True)
    kits_per_person = st.number_input(
        "Relief kits per person", min_value=0.1, max_value=5.0, value=1.0
    )
    if st.button("Optimize resource allocation"):
        try:
            cost = distance_matrix(warehouses, zones) * 0.1
            demand = zones["population"].astype(float).to_numpy() * kits_per_person
            allocation, unmet, total = core.transport_lp(
                warehouses["stock"],
                demand,
                cost,
                zones["risk"],
            )
            out = pd.DataFrame(
                allocation, index=warehouses["warehouse"], columns=zones["zone"]
            )
            st.markdown("### Warehouse-to-zone allocation")
            st.dataframe(out, use_container_width=True)

            allocated_by_zone = np.asarray(allocation, dtype=float).sum(axis=0)
            unmet_by_zone = np.asarray(unmet, dtype=float)
            demand_frame = pd.DataFrame({
                "Zone": zones["zone"].astype(str).to_numpy(),
                "Required kits": np.round(demand, 1),
                "Allocated kits": np.round(allocated_by_zone, 1),
                "Unmet demand (kits)": np.round(unmet_by_zone, 1),
            })
            demand_frame["Coverage (%)"] = np.where(
                demand_frame["Required kits"] > 0,
                np.round(
                    demand_frame["Allocated kits"] /
                    demand_frame["Required kits"] * 100, 1
                ),
                100.0,
            )
            st.markdown("### Demand fulfilment by zone")
            st.dataframe(demand_frame, use_container_width=True, hide_index=True)

            a, b, c = st.columns(3)
            a.metric("Estimated transport objective", f"{total:.2f}")
            b.metric("Total unmet demand", f"{unmet_by_zone.sum():.1f} kits")
            c.metric(
                "Demand coverage",
                f"{(allocated_by_zone.sum() / demand.sum() * 100):.1f}%"
                if demand.sum() > 0 else "100.0%"
            )
            results["resource_plan"] = out.reset_index()
            results["resource_demand_summary"] = demand_frame
        except Exception as exc:
            st.error(f"Resource optimization failed: {exc}")

    st.divider()
    st.markdown("#### Quantum warehouse site-selection experiment")
    n = len(warehouses)
    if n:
        pick = st.number_input(
            "Number of warehouse sites to select",
            min_value=1, max_value=n, value=min(2, n)
        )
        try:
            cost_site = (
                distance_matrix(warehouses, zones) * zones["risk"].values
            ).sum(axis=1)
            cost_site = cost_site / max(float(cost_site.max()), 1.0)
            Q, const = core.warehouse_qubo(cost_site, int(pick), 3.0)
            show_experiment(
                "warehouse_qaoa", Q, const, list(warehouses["warehouse"]),
                lambda x: x.sum() == int(pick)
            )
        except Exception as exc:
            st.error(f"Warehouse quantum model failed: {exc}")


# ---------- Shelters ----------

elif page == "Shelters":
    st.subheader("Shelter assignment")

    # 1. Show map immediately, before clicking the button
    st.markdown("#### Interactive shelter location map")

    try:
        center = [
            shelters["lat"].astype(float).mean(),
            shelters["lon"].astype(float).mean()
        ]

        shelter_map = folium.Map(
            location=center,
            zoom_start=8,
            tiles="OpenStreetMap",
            control_scale=True
        )

        for i, row in shelters.iterrows():
            folium.Marker(
                location=[float(row["lat"]), float(row["lon"])],
                tooltip=str(row["shelter"]),
                popup=(
                    f'<b>{row["shelter"]}</b><br>'
                    f'Capacity: {row["capacity"]} people'
                ),
                icon=folium.Icon(
                    color="green",
                    icon="home",
                    prefix="fa"
                )
            ).add_to(shelter_map)

        shelter_map.fit_bounds([
            [float(shelters["lat"].min()), float(shelters["lon"].min())],
            [float(shelters["lat"].max()), float(shelters["lon"].max())]
        ])

        st_folium(
            shelter_map,
            use_container_width=True,
            height=500,
            key="shelter_map"
        )

    except Exception as exc:
        st.error(f"Shelter map could not be displayed: {exc}")

    # 2. Assignment button comes AFTER the map
    st.markdown("#### Assign people to shelters")

    if st.button("Assign people to shelters"):
        try:
            dist = distance_matrix(zones, shelters)

            allocation, unmet, total = core.transport_lp(
                shelters["capacity"],
                zones["population"],
                dist.T,
                zones["risk"]
            )

            out = pd.DataFrame(
                allocation.T,
                index=zones["zone"],
                columns=shelters["shelter"]
            )

            st.dataframe(out, use_container_width=True)
            st.metric("People not assigned", f"{sum(unmet):.0f}")

            results["shelter_plan"] = out.reset_index()

        except Exception as exc:
            st.error(f"Shelter assignment failed: {exc}")

    st.dataframe(shelters, use_container_width=True, hide_index=True)


# ---------- Evacuation ----------

elif page == "Evacuation":
    st.subheader("Evacuation route planner")
    st.caption(
        "The highlighted path follows the connected sample road segments in "
        "roads_demo.csv. This is a demonstration network, not live Google Maps "
        "navigation or an officially verified safe route."
    )

    required_road_cols = {
        "from", "to", "minutes", "blocked",
        "from_lat", "from_lon", "to_lat", "to_lon"
    }
    if not required_road_cols.issubset(roads.columns):
        st.error(
            "The roads dataset needs from, to, minutes, blocked, "
            "from_lat, from_lon, to_lat and to_lon columns. "
            "Replace roads_demo.csv with the updated file supplied with this app."
        )
    elif zones.empty or shelters.empty:
        st.warning("Zone or shelter dataset is empty.")
    else:
        try:
            # Build a node-to-coordinate lookup from road segment endpoints.
            node_coords = {}
            for _, road in roads.iterrows():
                node_coords[str(road["from"])] = (
                    float(road["from_lat"]), float(road["from_lon"])
                )
                node_coords[str(road["to"])] = (
                    float(road["to_lat"]), float(road["to_lon"])
                )

            # Zone and shelter coordinates are authoritative for their named nodes.
            for row in zones.itertuples(index=False):
                node_coords[str(row.zone)] = (float(row.lat), float(row.lon))
            for row in shelters.itertuples(index=False):
                node_coords[str(row.shelter)] = (float(row.lat), float(row.lon))

            zone_names = zones["zone"].astype(str).tolist()
            selected_zone = st.selectbox(
                "Select affected zone", zone_names, key="evacuation_zone_choice"
            )
            selected_zone_row = zones[
                zones["zone"].astype(str) == selected_zone
            ].iloc[0]

            options = []
            for shelter_name in shelters["shelter"].astype(str):
                for path, minutes in core.routes(
                    roads, selected_zone, shelter_name, k=3
                ):
                    options.append({
                        "shelter": shelter_name,
                        "path": path,
                        "minutes": float(minutes),
                    })
            options.sort(key=lambda item: item["minutes"])

            if not options:
                st.warning(
                    "No connected route was found from this zone to the available shelters. "
                    "Check that the road endpoints match the zone and shelter names."
                )
            else:
                chosen = options[0]
                st.markdown("### Recommended route")
                c1, c2 = st.columns(2)
                c1.metric("Suggested shelter", chosen["shelter"])
                c2.metric("Sample travel time", f'{chosen["minutes"]:.1f} min')
                st.write(" **Route:** " + " → ".join(chosen["path"]))

                # Draw all available sample roads as muted lines.
                center = [
                    float(selected_zone_row["lat"]),
                    float(selected_zone_row["lon"])
                ]
                route_map = folium.Map(
                    location=center,
                    zoom_start=13,
                    tiles="OpenStreetMap",
                    control_scale=True
                )

                for _, road in roads.iterrows():
                    if int(road["blocked"]) == 0:
                        folium.PolyLine(
                            locations=[
                                [float(road["from_lat"]), float(road["from_lon"])],
                                [float(road["to_lat"]), float(road["to_lon"])]
                            ],
                            color="#7b8794",
                            weight=4,
                            opacity=0.55,
                            tooltip=f'{road["from"]} → {road["to"]} | {road["minutes"]} min'
                        ).add_to(route_map)

                # Highlight the selected route by following each road segment.
                for node_a, node_b in zip(chosen["path"], chosen["path"][1:]):
                    edge = roads[
                        (
                            (roads["from"].astype(str) == str(node_a)) &
                            (roads["to"].astype(str) == str(node_b))
                        ) |
                        (
                            (roads["from"].astype(str) == str(node_b)) &
                            (roads["to"].astype(str) == str(node_a))
                        )
                    ]
                    if edge.empty:
                        continue
                    road = edge.iloc[0]
                    if str(road["from"]) == str(node_a):
                        coords = [
                            [float(road["from_lat"]), float(road["from_lon"])],
                            [float(road["to_lat"]), float(road["to_lon"])]
                        ]
                    else:
                        coords = [
                            [float(road["to_lat"]), float(road["to_lon"])],
                            [float(road["from_lat"]), float(road["from_lon"])]
                        ]
                    folium.PolyLine(
                        locations=coords,
                        color="#1769ff",
                        weight=8,
                        opacity=0.95,
                        tooltip=f"Selected route: {node_a} → {node_b}"
                    ).add_to(route_map)

                # Show all affected zones and all shelters on the map.
                for _, row in zones.iterrows():
                    folium.Marker(
                        location=[float(row["lat"]), float(row["lon"])],
                        tooltip=str(row["zone"]),
                        popup=(
                            f"<b>Affected zone:</b> {row['zone']}<br>"
                            f"<b>Population:</b> {row['population']}<br>"
                            f"<b>Risk priority:</b> {row['risk']}"
                        ),
                        icon=folium.Icon(color="red", icon="warning-sign")
                    ).add_to(route_map)

                for _, row in shelters.iterrows():
                    folium.Marker(
                        location=[float(row["lat"]), float(row["lon"])],
                        tooltip=str(row["shelter"]),
                        popup=(
                            f"<b>Shelter:</b> {row['shelter']}<br>"
                            f"<b>Capacity:</b> {row['capacity']} people"
                        ),
                        icon=folium.Icon(color="green", icon="home", prefix="fa")
                    ).add_to(route_map)

                # Add small junction markers for road-network readability.
                endpoint_nodes = set(roads["from"].astype(str)) | set(roads["to"].astype(str))
                named_locations = set(zone_names) | set(shelters["shelter"].astype(str))
                for node in sorted(endpoint_nodes - named_locations):
                    if node in node_coords:
                        folium.CircleMarker(
                            location=node_coords[node],
                            radius=3,
                            color="#596579",
                            fill=True,
                            fill_opacity=0.8,
                            tooltip=f"Road junction: {node}"
                        ).add_to(route_map)

                all_road_coords = pd.concat([
                    roads[["from_lat", "from_lon"]].rename(
                        columns={"from_lat": "lat", "from_lon": "lon"}
                    ),
                    roads[["to_lat", "to_lon"]].rename(
                        columns={"to_lat": "lat", "to_lon": "lon"}
                    ),
                ], ignore_index=True).dropna()
                route_map.fit_bounds([
                    [float(all_road_coords["lat"].min()), float(all_road_coords["lon"].min())],
                    [float(all_road_coords["lat"].max()), float(all_road_coords["lon"].max())]
                ])
                st_folium(
                    route_map,
                    use_container_width=True,
                    height=620,
                    key="evacuation_route_map"
                )

                if len(options) > 1:
                    st.markdown("### Alternative routes")
                    alt_frame = pd.DataFrame([
                        {
                            "Destination shelter": item["shelter"],
                            "Route": " → ".join(item["path"]),
                            "Travel time (sample min)": round(item["minutes"], 1)
                        }
                        for item in options[1:4]
                    ])
                    st.dataframe(
                        alt_frame, use_container_width=True, hide_index=True
                    )

            # Keep the summary for every zone in the report.
            plan = []
            for _, zone_row in zones.sort_values(
                "risk", ascending=False
            ).iterrows():
                all_options = []
                for shelter_name in shelters["shelter"].astype(str):
                    for path, minutes in core.routes(
                        roads, str(zone_row["zone"]), shelter_name, k=1
                    ):
                        all_options.append((path, float(minutes), shelter_name))
                all_options.sort(key=lambda item: item[1])
                best = all_options[0] if all_options else None
                plan.append({
                    "Zone": zone_row["zone"],
                    "Priority": zone_row["risk"],
                    "Population": zone_row["population"],
                    "Suggested shelter": best[2] if best else "No route",
                    "Route": " → ".join(best[0]) if best else "No route in network",
                    "Travel time (sample min)": round(best[1], 1) if best else None
                })
            route_summary = pd.DataFrame(plan)
            st.markdown("### Route summary for all zones")
            st.dataframe(route_summary, use_container_width=True, hide_index=True)
            results["evacuation_plan"] = route_summary

        except Exception as exc:
            st.error(f"Evacuation route map error: {exc}")


# ---------- Incident register ----------

elif page == "Incident register":
    st.subheader("Emergency incident register")
    db = sqlite3.connect(ROOT / "incidents.db")
    db.execute("""
        CREATE TABLE IF NOT EXISTS incidents(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hazard TEXT, district TEXT, event_date TEXT, severity TEXT,
            affected INTEGER, team TEXT, status TEXT, notes TEXT
        )
    """)
    with st.form("new_incident", clear_on_submit=True):
        a, b = st.columns(2)
        hazard = a.selectbox("Hazard", list(core.HAZARDS.keys()))
        district = b.text_input("District / location")
        event_date = a.date_input("Date")
        severity = b.selectbox("Severity", core.LEVELS)
        affected = a.number_input("People affected", min_value=0, step=1)
        team = b.text_input("Response team")
        status = st.selectbox(
            "Status",
            ["Reported", "Under assessment", "Response planned", "In progress", "Resolved"],
        )
        notes = st.text_area("Notes")
        submitted = st.form_submit_button("Save incident")
        if submitted:
            db.execute(
                """INSERT INTO incidents
                (hazard,district,event_date,severity,affected,team,status,notes)
                VALUES(?,?,?,?,?,?,?,?)""",
                (
                    hazard, district, str(event_date), severity,
                    int(affected), team, status, notes
                ),
            )
            db.commit()
            st.success("Incident saved.")
    incidents = pd.read_sql_query(
        "SELECT * FROM incidents ORDER BY id DESC", db
    )
    st.dataframe(incidents, use_container_width=True, hide_index=True)
    db.close()


# ---------- Reports ----------

elif page == "Reports":
    st.subheader("Project report")
    if not results:
        st.info(
            "Run a rainfall/river analysis or planning module first. "
            "Its results will appear here."
        )
    else:
        for name, frame in results.items():
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            st.dataframe(frame, use_container_width=True)
        report = "\n\n".join(
            f"{name.upper()}\n{frame.to_string(index=False)}"
            for name, frame in results.items()
        )
        st.download_button(
            "Download report as TXT", report,
            "uc077_report.txt", "text/plain"
        )
        combined = pd.concat(
            {key: frame for key, frame in results.items()},
            names=["section"]
        )
        st.download_button(
            "Download results as CSV", combined.to_csv(),
            "uc077_results.csv", "text/csv"
        )
