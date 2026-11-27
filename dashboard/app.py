"""Local Streamlit dashboard for historical demand and held-out inventory replay."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from weekly_demand import load_weeks


ROOT = Path(__file__).resolve().parents[1]
SALES = ROOT / "data/raw/sales_with_sku.csv"
REPLAY = ROOT / "rl_results/holdout.csv"
POLICIES = {"q_learning": "Q-learning", "order_up_to": "Order-up-to"}
COLORS = alt.Scale(domain=list(POLICIES.values()), range=["#087e8b", "#5865a7"])


def week_label(value):
    return pd.Timestamp(value).strftime("%d %b %Y")


@st.cache_data
def load_data(sales_modified, replay_modified):
    weeks, counts = load_weeks(SALES)
    names = pd.read_csv(SALES, usecols=["SKU", "SKU_Name"]).drop_duplicates("SKU")
    labels = {row.SKU: f"{row.SKU_Name} · {row.SKU}" for row in names.itertuples()}
    demand = pd.DataFrame(
        [(week, sku, counts[sku][week]) for sku in sorted(counts) for week in weeks],
        columns=["week", "sku", "transactions"],
    )
    demand["week"] = pd.to_datetime(demand["week"])
    demand["estimate"] = demand.groupby("sku")["transactions"].transform(
        lambda series: series.shift().rolling(4).mean()
    )
    replay = pd.read_csv(REPLAY, parse_dates=["week"]).merge(
        demand[["week", "sku", "estimate"]], on=["week", "sku"], validate="many_to_one",
    )
    replay["estimate"] = replay["estimate"].clip(lower=1)
    replay["policy_name"] = replay["policy"].map(POLICIES)
    return demand, replay, labels


def overview(demand, replay, labels):
    weeks = sorted(demand["week"].dt.strftime("%Y-%m-%d").unique(), reverse=True)
    products = sorted(labels, key=labels.get)
    left, right = st.columns(2)
    week = pd.Timestamp(left.selectbox("Week starting", weeks, format_func=week_label))
    sku = right.selectbox("Product demand history", products, format_func=labels.get)
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Top products")
        top = demand.loc[demand["week"].eq(week)].nlargest(10, "transactions").copy()
        top["product"] = top["sku"].map(labels)
        st.altair_chart(alt.Chart(top).mark_bar(color="#087e8b", cornerRadiusEnd=3).encode(
            x=alt.X("transactions:Q", title="Sales transactions"),
            y=alt.Y("sku:N", sort="-x", title=None),
            tooltip=["product:N", "transactions:Q"],
        ), width="stretch")
    with chart_right:
        st.subheader("Demand over time")
        history = demand.loc[demand["sku"].eq(sku)].rename(columns={
            "transactions": "Observed transactions", "estimate": "Four-week estimate",
        }).melt(id_vars="week", value_vars=["Observed transactions", "Four-week estimate"],
                var_name="Series", value_name="Demand")
        st.altair_chart(alt.Chart(history).mark_line(strokeWidth=2.5).encode(
            x=alt.X("week:T", title="Week starting"), y=alt.Y("Demand:Q", title="Transactions"),
            color=alt.Color("Series:N", scale=alt.Scale(range=["#5865a7", "#087e8b"])),
            strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(
                domain=["Observed transactions", "Four-week estimate"], range=[[1, 0], [6, 4]],
            ), legend=None),
            tooltip=[alt.Tooltip("week:T", format="%d %b %Y"), "Series:N", alt.Tooltip("Demand:Q", format=".1f")],
        ), width="stretch")
        st.caption("Each estimate uses the four weeks before its plotted date.")

    st.subheader("What to reorder")
    orders = replay.loc[replay["week"].eq(week) & replay["policy"].eq("q_learning")].copy()
    if orders.empty:
        st.info("Choose a week from the held-out replay to see simulated stock and orders.")
        return
    orders["At risk"] = orders["opening_stock"].lt(orders["estimate"])
    orders["Product"] = orders["sku"].map(labels)
    orders = orders.sort_values(["At risk", "order"], ascending=False)
    st.dataframe(orders[["Product", "opening_stock", "estimate", "order", "At risk"]], hide_index=True,
                 column_config={"opening_stock": "Opening stock", "estimate": st.column_config.NumberColumn(
                     "Estimated weekly demand", format="%.1f"), "order": "RL recommended order"})
    st.caption("Risk means opening stock is below the estimated demand for that week.")


def inventory_replay(replay, labels):
    left, right = st.columns(2)
    sku = left.selectbox("Replay product", sorted(replay["sku"].unique(), key=labels.get),
                         format_func=labels.get)
    history = replay.loc[replay["sku"].eq(sku)].sort_values("week")
    weeks = list(history["week"].drop_duplicates())
    start = pd.Timestamp(right.selectbox("Starting week", [week.date().isoformat() for week in weeks],
                                         format_func=week_label))
    identity = (sku, start)
    if st.session_state.get("replay_identity") != identity:
        st.session_state.update(replay_identity=identity, replay_week=weeks.index(start), revealed=False)
    controls = st.columns(3)
    controls[0].button("Reveal outcome", disabled=st.session_state.revealed, type="primary",
                       on_click=st.session_state.update, kwargs={"revealed": True})
    controls[1].button("Next week", disabled=not st.session_state.revealed
                       or st.session_state.replay_week == len(weeks) - 1,
                       on_click=st.session_state.update,
                       kwargs={"replay_week": st.session_state.replay_week + 1, "revealed": False})
    controls[2].button("Reset replay", on_click=st.session_state.update,
                       kwargs={"replay_week": weeks.index(start), "revealed": False})

    week = weeks[st.session_state.replay_week]
    current = history.loc[history["week"].eq(week)]
    st.subheader(f"Week starting {week:%d %B %Y}")
    st.caption("Each policy starts from its recorded stock for the selected week. This week’s order arrives next week.")
    decisions = current[["policy_name", "opening_stock", "estimate", "order"]].rename(columns={
        "policy_name": "Policy", "opening_stock": "Opening stock", "estimate": "Estimated demand",
        "order": "Order for next week",
    })
    st.dataframe(decisions, hide_index=True, column_config={
        "Estimated demand": st.column_config.NumberColumn(format="%.1f"),
    })
    if st.session_state.revealed:
        st.subheader(f"Outcome · {current['demand'].iloc[0]} observed transactions")
        outcomes = current.assign(filled=current["demand"] - current["lost_demand"])
        st.dataframe(outcomes[["policy_name", "filled", "lost_demand", "closing_stock", "cost"]].rename(columns={
            "policy_name": "Policy", "filled": "Filled demand", "lost_demand": "Missed demand",
            "closing_stock": "Closing stock", "cost": "Weekly cost",
        }), hide_index=True)
        if week == weeks[-1]:
            st.info("Replay complete. Choose another product or starting week to continue.")

    completed = history.loc[history["week"].ge(start) & (
        history["week"].le(week) if st.session_state.revealed else history["week"].lt(week)
    )].copy()
    st.subheader("Replay performance")
    if completed.empty:
        st.caption("Reveal the first outcome to compare cost, fill rate and stockouts.")
        return
    totals = completed.assign(stockout=completed["lost_demand"].gt(0)).groupby("policy_name").agg(
        demand=("demand", "sum"), lost=("lost_demand", "sum"),
        cost=("cost", "sum"), stockout=("stockout", "sum"),
    )
    totals["Fill rate (%)"] = 100 * (totals["demand"] - totals["lost"]) / totals["demand"].where(totals["demand"].gt(0))
    st.dataframe(totals[["cost", "Fill rate (%)", "stockout"]].reset_index().rename(columns={
        "policy_name": "Policy", "cost": "Cumulative cost", "stockout": "Weeks with stockouts",
    }), hide_index=True, column_config={"Fill rate (%)": st.column_config.NumberColumn(format="%.2f")})
    completed["cumulative_cost"] = completed.groupby("policy_name")["cost"].cumsum()
    st.altair_chart(alt.Chart(completed).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("week:T", title="Week starting"), y=alt.Y("cumulative_cost:Q", title="Cumulative simulated cost"),
        color=alt.Color("policy_name:N", title="Policy", scale=COLORS),
        tooltip=[alt.Tooltip("week:T", format="%d %b %Y"), "policy_name:N", "cumulative_cost:Q"],
    ), width="stretch")


st.set_page_config(page_title="Retail Demand & Inventory", layout="wide")
st.title("Retail Demand & Inventory")
st.caption("Historical sales transactions · Simulated inventory and replenishment")
try:
    demand, replay, labels = load_data(SALES.stat().st_mtime_ns, REPLAY.stat().st_mtime_ns)
except (OSError, ValueError, KeyError) as error:
    st.error(f"Dashboard data could not be loaded. Run `python -m inventory_rl` from the project root. {error}")
    st.stop()

demand_tab, replay_tab = st.tabs(["Demand overview", "RL Inventory Replay"])
with demand_tab:
    overview(demand, replay, labels)
with replay_tab:
    inventory_replay(replay, labels)
