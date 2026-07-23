"""A Streamlit dashboard over the central agent database.

Run it with:  uv run --group dashboard streamlit run dashboard.py

Only the SQLite backend is browsable (the file backend keeps sessions per-workdir).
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


def overview(sessions: list[dict[str, Any]]) -> None:
    """Metric tiles, a cost-over-time chart, and the sessions table."""
    total_cost = sum(float(s["cost_usd"] or 0) for s in sessions)
    total_tokens = sum(int(s["tokens"] or 0) for s in sessions)

    cols = st.columns(3)
    cols[0].metric("Sessions", len(sessions))
    cols[1].metric("Cost", f"${total_cost:.4f}")
    cols[2].metric("Tokens", f"{total_tokens:,}")

    if not sessions:
        st.info("No sessions match these filters yet.")
        return

    frame = pd.DataFrame(sessions)
    frame["day"] = pd.to_datetime(frame["created_at"]).dt.date

    st.subheader("Cost over time")
    st.bar_chart(frame.groupby("day")["cost_usd"].sum())

    st.subheader("Sessions")
    st.dataframe(
        frame[
            [
                "session_id",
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


def session_detail(db: store.SqliteStore, sessions: list[dict[str, Any]]) -> None:
    """A timeline of the selected session's events, payloads expanded into columns."""
    st.subheader("Session detail")
    if not sessions:
        return

    session_id = st.selectbox("Inspect a session", [s["session_id"] for s in sessions])
    events = db.session_events(str(session_id))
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
    st.set_page_config(page_title="baby-agent sessions", layout="wide")
    st.title("baby-agent")

    db = open_store()
    project, since, until = sidebar_filters(db)
    sessions = db.list_sessions(project=project, since=since, until=until)

    overview(sessions)
    session_detail(db, sessions)


if __name__ == "__main__":
    main()
