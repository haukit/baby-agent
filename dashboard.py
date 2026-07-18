"""A Streamlit dashboard over the central agent database.

Run it with:  uv run --group dashboard streamlit run dashboard.py

Only the SQLite backend is browsable (the file backend keeps runs per-workdir).
All querying lives on SqliteStore; this module is just presentation.
"""

from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from baby_agent import config, store


@st.cache_resource
def open_store() -> store.SqliteStore:
    """Open the central database once and reuse it across reruns."""
    return store.SqliteStore(config.DB_PATH)


def sidebar_filters(db: store.SqliteStore) -> tuple[str | None, str | None, str | None]:
    """Render the project and date-range controls; return the chosen filters."""
    with st.sidebar:
        st.header("Filters")

        choices = ["All projects", *db.projects()]
        picked = st.selectbox("Project", choices)
        project = None if picked == "All projects" else picked

        today = date.today()
        span = st.date_input("Created between", [today - timedelta(days=30), today])

    if isinstance(span, tuple) and len(span) == 2:
        return project, str(span[0]), str(span[1])
    return project, None, None


def overview(runs: list[dict[str, Any]]) -> None:
    """Metric tiles, a cost-over-time chart, and the runs table."""
    total_cost = sum(float(r["cost_usd"] or 0) for r in runs)
    total_tokens = sum(int(r["tokens"] or 0) for r in runs)

    cols = st.columns(3)
    cols[0].metric("Runs", len(runs))
    cols[1].metric("Cost", f"${total_cost:.4f}")
    cols[2].metric("Tokens", f"{total_tokens:,}")

    if not runs:
        st.info("No runs match these filters yet.")
        return

    frame = pd.DataFrame(runs)
    frame["day"] = pd.to_datetime(frame["created_at"]).dt.date

    st.subheader("Cost over time")
    st.bar_chart(frame.groupby("day")["cost_usd"].sum())

    st.subheader("Runs")
    st.dataframe(
        frame[
            [
                "run_id",
                "created_at",
                "project",
                "task",
                "outcome",
                "cost_usd",
                "tokens",
                "iterations",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def run_detail(db: store.SqliteStore, runs: list[dict[str, Any]]) -> None:
    """A timeline of the selected run's events, payloads expanded into columns."""
    st.subheader("Run detail")
    if not runs:
        return

    run_id = st.selectbox("Inspect a run", [r["run_id"] for r in runs])
    events = db.run_events(str(run_id))
    st.caption(f"{len(events)} events")
    st.dataframe(
        pd.DataFrame(
            [{"ts": e["ts"], "event": e["event"], **e["data"]} for e in events]
        ),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    """Render the whole dashboard for one Streamlit run."""
    st.set_page_config(page_title="baby-agent runs", layout="wide")
    st.title("baby-agent")

    db = open_store()
    project, since, until = sidebar_filters(db)
    runs = db.list_runs(project=project, since=since, until=until)

    overview(runs)
    run_detail(db, runs)


if __name__ == "__main__":
    main()
