import calendar
import pickle
from datetime import date, time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed/flights_processed.parquet"
MODEL = ROOT / "models/xgb_model.pkl"
TEAL = "#137F79"
BLUE = "#426BB4"
CARRIERS = {
    "WN": "Southwest", "DL": "Delta", "AA": "American", "UA": "United",
    "OO": "SkyWest", "EV": "ExpressJet", "B6": "JetBlue", "MQ": "Envoy Air",
    "AS": "Alaska", "US": "US Airways", "NK": "Spirit", "F9": "Frontier",
    "HA": "Hawaiian", "VX": "Virgin America", "YX": "Republic", "OH": "PSA",
    "9E": "Endeavor", "YV": "Mesa", "FL": "AirTran", "G4": "Allegiant",
}
CITIES = {
    "ATL": "Atlanta", "LAX": "Los Angeles", "ORD": "Chicago O'Hare",
    "DFW": "Dallas/Fort Worth", "DEN": "Denver", "JFK": "New York JFK",
    "SFO": "San Francisco", "SEA": "Seattle", "LAS": "Las Vegas",
    "CLT": "Charlotte", "MCO": "Orlando", "MIA": "Miami", "PHX": "Phoenix",
    "IAH": "Houston Intercontinental", "BOS": "Boston", "MSP": "Minneapolis",
    "DTW": "Detroit", "EWR": "Newark", "LGA": "New York LaGuardia",
    "PHL": "Philadelphia", "SLC": "Salt Lake City", "BWI": "Baltimore",
    "SAN": "San Diego", "DCA": "Washington National", "IAD": "Washington Dulles",
    "HNL": "Honolulu", "MDW": "Chicago Midway", "OAK": "Oakland",
}
CAUSES = {"CARRIER_DELAY": "Carrier", "WEATHER_DELAY": "Weather",
          "NAS_DELAY": "National airspace system", "SECURITY_DELAY": "Security",
          "LATE_AIRCRAFT_DELAY": "Late aircraft"}
PAGES = ["Overview", "Flight predictor", "Airlines", "Airports & routes",
         "Delay causes", "Model notes"]

st.set_page_config(page_title="Flight Delay Intelligence", page_icon="✈", layout="wide")

st.html("""
<style>
.st-key-overview_intro {
    background: linear-gradient(115deg, #103639, #135854);
    border-radius: 16px;
    padding: clamp(1.2rem, 3vw, 2.4rem);
    margin-bottom: .7rem;
}
.st-key-overview_intro h1 { color: #ffffff; letter-spacing: -.035em; }
.st-key-overview_intro p { color: #d9eeea; max-width: 64ch; }
.st-key-workspace { border-top: 4px solid #16877c; padding-top: .8rem; }
.st-key-risk_panel { border-top: 4px solid #16877c; }
.flight-risk-score {
    margin: 0;
    padding: 1rem 1.25rem;
    border-radius: 12px;
    background: #104d4a;
    color: #fff;
}
.flight-risk-score dt { font-weight: 600; color: #bef2e8; }
.flight-risk-score dd {
    margin: .25rem 0 0;
    font-size: clamp(2.5rem, 5vw, 4rem);
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}
.flight-risk-score small { font-size: 1.1rem; font-weight: 500; color: #bef2e8; }
</style>
""")

@st.cache_resource
def load_data(stamp):
    import pyarrow.parquet as pq

    fields = pq.read_schema(DATA).names
    columns = ["OP_CARRIER", "ORIGIN", "DEST", "DISTANCE", "CRS_DEP_TIME", "CRS_ARR_TIME",
               "MONTH", "DAY_OF_WEEK", "ARR_DELAY", *CAUSES]
    if "ARR_DEL15" in fields:
        columns.append("ARR_DEL15")
    flights = pd.read_parquet(DATA, columns=columns)
    if "ARR_DEL15" not in flights:
        flights["ARR_DEL15"] = flights["ARR_DELAY"] >= 15
    for col in ["OP_CARRIER", "ORIGIN", "DEST"]:
        flights[col] = flights[col].astype("category")
    return flights


@st.cache_resource
def load_model(stamp):
    with MODEL.open("rb") as file:
        return pickle.load(file)


@st.cache_resource
def predictor_tables(stamp):
    flights = load_data(stamp)
    groups = ["ORIGIN", "DEST", "OP_CARRIER"]
    routes = flights.groupby(groups, observed=True)["ARR_DEL15"].agg(["size", "mean"])
    distances = flights.groupby(["ORIGIN", "DEST"], observed=True)["DISTANCE"].first()
    schedules = flights.groupby(groups + ["CRS_DEP_TIME", "CRS_ARR_TIME"], observed=True).size()
    rates = {col: flights.groupby(col, observed=True)["ARR_DEL15"].mean() for col in groups}
    return routes.sort_index(), distances, schedules.sort_index(), rates


def airport(code):
    return f"{code} · {CITIES[code]}" if code in CITIES else code


def carrier(code):
    return f"{CARRIERS.get(code, code)} ({code})"


def hour_label(hour):
    if hour == 24:
        return "Midnight (24:00)"
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def summary(flights, groups):
    return flights.groupby(groups, observed=True)["ARR_DEL15"].agg(
        Flights="size", Rate="mean").reset_index()


def rate_chart(table, group, title, order=None, line=False):
    chart = alt.Chart(table)
    chart = chart.mark_line(color=BLUE, point=True) if line else chart.mark_bar(color=TEAL)
    chart = chart.encode(
        x=alt.X(f"{group}:O", sort=order, title=title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Rate:Q", title="Delayed arrivals", axis=alt.Axis(format=".0%")),
        tooltip=[group, alt.Tooltip("Rate:Q", title="Delayed", format=".1%"),
                 alt.Tooltip("Flights:Q", format=",")])
    st.altair_chart(chart.properties(height=235), width="stretch")


def ranking(table):
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Rate": st.column_config.NumberColumn("Delay rate", format="percent"),
        "Flights": st.column_config.NumberColumn(format="localized"),
    })


def open_predictor():
    st.session_state.page = "Flight predictor"


if not DATA.exists():
    st.error("The dashboard needs data/processed/flights_processed.parquet.")
    st.stop()
stamp = DATA.stat().st_mtime_ns
df = load_data(stamp)

with st.sidebar:
    with st.container(key="workspace"):
        st.header("✈ Flight intelligence")
    page = st.radio("Workspace", PAGES, key="page")
    st.divider()
    st.caption("DATA SOURCE")
    st.markdown("**U.S. Bureau of Transportation Statistics**")
    st.caption("Domestic flights · 2014–2018")

if page == "Overview":
    with st.container(key="overview_intro"):
        st.title("Flight delay overview")
        st.write("U.S. domestic flights, 2014–2018. A delayed flight arrives at least 15 minutes behind schedule.")
    kpis = st.columns(4)
    kpis[0].metric("Flights in sample", f"{len(df):,}", border=True)
    kpis[1].metric("Delayed arrivals", f"{df.ARR_DEL15.mean():.1%}", border=True)
    kpis[2].metric("Reporting airlines", df.OP_CARRIER.nunique(), border=True)
    kpis[3].metric("Departure airports", df.ORIGIN.nunique(), border=True)
    with st.container(border=True):
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.subheader("Explore a flight")
        left.write("Choose an itinerary to compare its model score with the route's historical delay rate.")
        right.button("Open flight predictor", type="primary", width="stretch", on_click=open_predictor)
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Seasonal pattern")
        monthly = summary(df, "MONTH")
        monthly["Month"] = monthly.MONTH.map(dict(enumerate(calendar.month_abbr)))
        rate_chart(monthly, "Month", "Calendar month", list(calendar.month_abbr)[1:])
    with right.container(border=True):
        st.subheader("Time of departure")
        hourly = summary(df, "CRS_DEP_TIME").rename(columns={"CRS_DEP_TIME": "Hour"})
        rate_chart(hourly, "Hour", "Scheduled departure hour (local)", list(range(24)), line=True)
    with st.container(border=True):
        st.subheader("Day of the week")
        days = summary(df, "DAY_OF_WEEK")
        days["Day"] = days.DAY_OF_WEEK.map(dict(enumerate(calendar.day_abbr)))
        rate_chart(days, "Day", "Scheduled departure day", list(calendar.day_abbr))

elif page == "Flight predictor":
    st.title("Flight predictor")
    st.caption("Explore a scheduled itinerary using routes and airlines observed in the 2014–2018 sample.")
    routes, distances, schedules, rates = predictor_tables(stamp)
    left, right = st.columns([3, 2], gap="large")
    with left.container(border=True):
        st.subheader("Your itinerary")
        a, b = st.columns(2)
        origins = sorted(routes.index.get_level_values("ORIGIN").unique())
        origin = a.selectbox("From", origins, index=origins.index("ATL") if "ATL" in origins else 0,
                             format_func=airport)
        destinations = sorted(routes.loc[origin].index.get_level_values("DEST").unique())
        dest = b.selectbox("To", destinations, format_func=airport,
                           index=destinations.index("LAX") if "LAX" in destinations else 0)
        codes = sorted(routes.loc[(origin, dest)].index, key=carrier)
        a, b = st.columns(2)
        code = a.selectbox("Operating airline", codes, format_func=carrier)
        day = b.date_input("Departure date", value=date(2018, 6, 15),
                           help="The model uses the month and weekday of this date.")
        st.divider()
        custom = st.toggle("Enter my own flight times")
        if custom:
            a, b = st.columns(2)
            dep = a.time_input("Scheduled departure", time(8), step=3600).hour
            arr = b.time_input("Scheduled arrival", time(11), step=3600).hour
        else:
            pairs = schedules.loc[(origin, dest, code)].sort_values(ascending=False).index.tolist()
            dep, arr = st.selectbox("Scheduled departure → arrival", pairs,
                                    format_func=lambda pair: f"{hour_label(pair[0])} → {hour_label(pair[1])}")
        st.caption("Local airport times, rounded down to the hour. Suggested pairs are ordered by frequency in the sample.")
        distance = int(distances.loc[(origin, dest)])
        st.markdown(f"**{origin} → {dest}** · {distance:,} miles · {day:%A}")
    with right.container(border=True, key="risk_panel"):
        st.subheader("Delay risk")
        if MODEL.exists():
            model = load_model(MODEL.stat().st_mtime_ns)
            inputs = pd.DataFrame([{
                "CRS_DEP_TIME": dep, "CRS_ARR_TIME": arr, "DISTANCE": distance,
                "MONTH": day.month, "DAY_OF_WEEK": day.weekday(),
                "CARRIER_ENCODED": rates["OP_CARRIER"][code],
                "ORIGIN_ENCODED": rates["ORIGIN"][origin], "DEST_ENCODED": rates["DEST"][dest],
            }])
            score = float(model.predict_proba(inputs)[0, 1])
            st.html(f"""
                <dl class="flight-risk-score">
                    <dt>Model risk score</dt>
                    <dd>{score * 100:.1f} <small>/ 100</small></dd>
                </dl>
            """)
            st.progress(score)
            st.caption("Higher scores indicate greater modeled risk.")
            with st.expander("View model inputs"):
                st.dataframe(inputs.T.rename(columns={0: "Value"}), width="stretch")
        else:
            st.warning("Model unavailable. Restore models/xgb_model.pkl to enable scoring.")
        st.divider()
        sample = routes.loc[(origin, dest, code)]
        st.metric("Historical delay rate", f"{sample['mean']:.1%}")
        st.caption(f"Observed among {int(sample['size']):,} flights on {carrier(code)} from {origin} to {dest}, across all schedules.")

elif page == "Airlines":
    st.title("Airline performance")
    st.caption("Compare delayed arrivals across operating carriers in the sample.")
    airlines = summary(df, "OP_CARRIER")
    airlines["Airline"] = airlines.OP_CARRIER.map(carrier)
    late = df.loc[df.ARR_DELAY > 0].groupby("OP_CARRIER", observed=True)["ARR_DELAY"].mean()
    airlines["Minutes late when late"] = airlines.OP_CARRIER.map(late).astype(float).round(1)
    airlines = airlines.sort_values("Rate")
    left, right = st.columns(2)
    for col, label, row in [(left, "Lowest delay rate", airlines.iloc[0]),
                             (right, "Highest delay rate", airlines.iloc[-1])]:
        col.metric(label, f"{row.Rate:.1%}", border=True, help=str(row.Airline))
        col.caption(f"{row.Airline} · {row.Flights:,} flights")
    st.subheader("Carrier comparison")
    rate_chart(airlines, "OP_CARRIER", "Carrier code", airlines.OP_CARRIER.tolist())
    ranking(airlines[["Airline", "Flights", "Rate", "Minutes late when late"]])

elif page == "Airports & routes":
    st.title("Airports & routes")
    st.caption("Explore departure airports by traffic and compare directional routes.")
    airports = summary(df, "ORIGIN")
    n = st.select_slider("Busiest airports to show", [10, 15, 20, 25, 30, 40, 50], value=15)
    busiest = airports.nlargest(n, "Flights")
    st.subheader("Delay rates at busy airports")
    st.altair_chart(alt.Chart(busiest).mark_bar(color=TEAL).encode(
        y=alt.Y("ORIGIN:N", sort="-x", title="Departure airport"),
        x=alt.X("Rate:Q", axis=alt.Axis(format=".0%"), title="Delayed arrivals"),
        tooltip=["ORIGIN", alt.Tooltip("Flights:Q", format=","), alt.Tooltip("Rate:Q", format=".1%")]),
        width="stretch")
    with st.expander("View airport traffic counts"):
        ranking(busiest.rename(columns={"ORIGIN": "Airport"}))
    st.subheader("Route comparison")
    st.caption("Includes routes with at least 500 sampled flights in the selected direction.")
    routes = summary(df, ["ORIGIN", "DEST"]).query("Flights >= 500").copy()
    routes["Route"] = routes.ORIGIN.astype(str) + " → " + routes.DEST.astype(str)
    routes = routes[["Route", "Flights", "Rate"]]
    left, right = st.columns(2)
    with left:
        st.markdown("**Highest delay rates**")
        ranking(routes.nlargest(10, "Rate"))
    with right:
        st.markdown("**Lowest delay rates**")
        ranking(routes.nsmallest(10, "Rate"))

elif page == "Delay causes":
    st.title("Reported delay causes")
    st.caption("Minutes attributed to each cause on flights that arrived at least 15 minutes late.")
    code = st.selectbox("Operating airline", [None] + sorted(df.OP_CARRIER.unique(), key=carrier),
                        format_func=lambda code: "All airlines" if code is None else carrier(code))
    selected = df.ARR_DEL15 == 1
    if code is not None:
        selected &= df.OP_CARRIER == code
    delayed = df.loc[selected, ["MONTH", *CAUSES]]
    totals = delayed[list(CAUSES)].sum().rename(index=CAUSES).sort_values(ascending=False)
    st.subheader("Total reported minutes")
    data = totals.rename_axis("Cause").reset_index(name="Minutes")
    st.altair_chart(alt.Chart(data).mark_bar(color=TEAL).encode(
        y=alt.Y("Cause:N", sort="-x", title=None), x=alt.X("Minutes:Q", title="Delay minutes"),
        tooltip=["Cause", alt.Tooltip("Minutes:Q", format=",.0f")]), width="stretch")
    st.subheader("Monthly pattern")
    months = delayed.groupby("MONTH")[list(CAUSES)].mean().rename(columns=CAUSES)
    months.index.name = "Month"
    st.line_chart(months, x_label="Calendar month", y_label="Average minutes per delayed flight")

else:
    st.title("Model notes")
    st.caption("How the original XGBoost model scores a scheduled flight.")
    with st.container(border=True):
        st.subheader("Reading the score")
        st.write("The target is an arrival delay of 15 minutes or more. The model uses scheduled hours, route distance, month, weekday and historical delay rates for the airline and airports.")
        st.write("The modeling notebook reports a ROC-AUC of 0.671 on a random split. Historical rates were computed before that split, so test outcomes influenced the inputs. Future-flight performance and probability calibration are unverified.")
    st.subheader("Which features moved the score?")
    st.caption("SHAP summarizes the original explanation sample. Points farther right on the impact plot push the model toward a delayed arrival.")
    for col, filename, label in zip(st.columns(2), ["shap_importance.png", "shap_beeswarm.png"],
                                     ["Average feature impact", "Direction of feature impact"]):
        with col.container(border=True):
            st.markdown(f"**{label}**")
            path = ROOT / "reports" / filename
            if path.exists():
                st.image(str(path), width="stretch")
            else:
                st.warning("This explanation image is unavailable.")
