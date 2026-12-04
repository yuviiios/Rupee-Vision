"""Read-only evidence graph and conversational analytics."""

import json
import os
import re
from urllib.parse import urlparse

import altair as alt
import pandas as pd
import requests
import streamlit as st

from rupeevision.dashboard.data import (
    ARCHIVE, DASHBOARD_ERRORS, UNITS, currency_pair, history_snapshot, model_label,
    phase3_scores, request_forecast,
)

GRAPH_QUERY = """
MATCH (c:Currency {code: $code})-[r]->(other)
WHERE (other:Currency OR other:EconomicIndicator OR other:CentralBankEvent)
  AND r.source_url IS NOT NULL
RETURN c.code AS origin, type(r) AS relationship,
       coalesce(other.name, other.code) AS entity, r.source_url AS source
ORDER BY relationship, entity LIMIT 50
"""


@st.cache_resource
def graph_driver(uri, user, _password):
    from neo4j import GraphDatabase

    return GraphDatabase.driver(uri, auth=(user, _password), connection_timeout=5)


@st.cache_data(ttl=300)
def graph_rows(code, uri, user, database):
    from neo4j import Query

    driver = graph_driver(uri, user, os.environ["NEO4J_PASSWORD"])
    with driver.session(database=database, default_access_mode="READ") as session:
        rows = [record.data() for record in session.run(Query(GRAPH_QUERY, timeout=8), code=code)]
    return [row for row in rows if row["entity"] and urlparse(row["source"]).scheme == "https"
            and urlparse(row["source"]).netloc]


def show_graph(code):
    st.header("Knowledge Graph")
    st.caption("Source-linked currency, indicator and central bank event relationships.")
    uri, user = os.getenv("NEO4J_URI"), os.getenv("NEO4J_USER")
    if not (uri and user and os.getenv("NEO4J_PASSWORD")):
        st.info("Connect a sourced Neo4j graph to explore economic relationships.")
        st.markdown(f"**{code} → quoted against → INR** · [RBI/FBIL archive]({ARCHIVE})")
        return
    try:
        edges = graph_rows(code, uri, user, os.getenv("NEO4J_DATABASE", "neo4j"))
    except Exception:
        st.warning("The graph could not be loaded. Check the read-only Neo4j connection.")
        return
    if not edges:
        st.info("No sourced relationships were returned for this currency.")
        return
    frame = pd.DataFrame(edges)
    view = frame.head(12).reset_index(names="row")
    links = alt.Chart(view.assign(start=0.12, end=0.72)).mark_rule(color="#82A8FF").encode(
        y=alt.Y("row:O", axis=None), x=alt.X("start:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
        x2="end:Q", tooltip=["origin", "relationship", "entity", "source"],
    )
    labels = alt.Chart(view.assign(pos=0.74)).mark_text(align="left", color="#F0F4FA").encode(
        y=alt.Y("row:O", axis=None), x=alt.X("pos:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
        text="entity:N",
    )
    st.caption(f"Outgoing links for {code} · first {len(view)} of {len(frame)} sourced edges")
    st.altair_chart((links + labels).properties(height=max(140, len(view) * 28)), width="stretch")
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={"source": st.column_config.LinkColumn("Evidence")})


def resolve_question(question, fallback_code):
    """Allowlisted analytics intents with a remembered pair for follow-ups."""
    upper = question.upper()
    code = next((c for c in UNITS if re.search(rf"\b{c}\b", upper)), fallback_code)
    amount = re.search(r"\b(\d{1,2})\s*[- ]?\s*(?:fixing\s+)?(?:session|day)", question, re.I)
    horizon = int(amount.group(1)) if amount else (1 if "tomorrow" in question.lower() else 7)
    if re.search(r"model|baseline|mae|accur|ridge|lstm|compare|best", question, re.I):
        intent = "performance"
    elif re.search(r"forecast|predict|outlook|ahead|tomorrow", question, re.I):
        intent = "forecast"
    elif re.search(r"latest|rate|price|fixing|change", question, re.I):
        intent = "fixing"
    else:
        intent = "unsupported"
    return intent, code, horizon


def assisted_intent(question, previous, endpoint, model, key):
    """Use an optional provider only to choose a supported query, never to write the answer."""
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": (
                    "Classify a request. Return only JSON with intent (fixing, forecast, "
                    "performance, unsupported), code (USD, EUR, JPY, GBP), and horizon (integer "
                    f"1 through 30). Previous currency: {previous}. Default horizon: 7. "
                    "For performance choose 1, 7 or 30 only. Use unsupported for unrelated questions."
                )},
                {"role": "user", "content": question[:600]},
            ],
        },
        timeout=(3, 8),
    )
    response.raise_for_status()
    parsed = json.loads(response.json()["choices"][0]["message"]["content"])
    intent, code, horizon = parsed["intent"], parsed["code"], parsed["horizon"]
    if (intent not in {"fixing", "forecast", "performance", "unsupported"} or code not in UNITS
            or type(horizon) is not int or not 1 <= horizon <= 30):
        raise ValueError("Invalid analytics intent")
    return intent, code, horizon


def analyst_answer(intent, code, horizon):
    """Compose only values retrieved from the active forecast API or scorecard."""
    if intent == "unsupported":
        return "I can check the latest fixing, forecast a supported horizon, or compare model MAE. Ask, for example, ‘Compare 7-session models for USD’."
    pair = currency_pair(code)
    if intent == "forecast" and not 1 <= horizon <= 30:
        return "Forecasts are available from 1 through 30 fixing sessions."
    if intent == "performance" and horizon not in (1, 7, 30):
        return "The published comparison supports 1, 7, and 30 fixing sessions."
    if intent == "performance":
        audit = phase3_scores()
        subset = audit[audit["period"].eq("historical_audit") & audit["currency"].eq(code)
                       & audit["horizon"].eq(horizon)].sort_values("mae")
        if subset.empty:
            return "There is no historical comparison for that selection."
        entries = ", ".join(f"{model_label(row.model)} {row.mae:.4f}" for row in subset.itertuples())
        return (f"**{pair} · {horizon}-session audit MAE** ({UNITS[code]}): {entries}. "
                f"Each model was scored on {subset.iloc[0]['samples']} paired forecast dates. "
                "[December model scorecard](https://github.com/yuviiios/Rupee-Vision/blob/master/artifacts/session_20261204/scorecard.csv).")
    if intent == "forecast":
        payload, values = request_forecast(horizon, False)
        model = model_label(payload.get("models", {}).get(code, "Legacy LSTM"))
        return (f"**{pair}** projects ₹{values[code].iloc[-1]:.4f} after {horizon} fixing sessions "
                f"({UNITS[code]}), using {model} and observations through {payload['as_of']}. "
                "Source: RupeeVision Forecast Lab.")
    history = history_snapshot(code, bool(st.session_state.get("cloud_mode")))
    if not history["observations"]:
        return "No published fixings are available for that currency."
    latest = history["observations"][-1]
    return (f"The latest **{pair}** fixing is ₹{latest['rate']:.4f} ({UNITS[code]}) "
            f"on {latest['date']}. [RBI/FBIL archive]({ARCHIVE}).")


def show_analyst(code):
    st.header("AI Analyst")
    st.caption("Ask for a fixing, forecast or MAE comparison. Answers use supported queries and cite their data.")
    endpoint, model, key = (os.getenv(name) for name in (
        "RUPEEVISION_ANALYST_ENDPOINT", "RUPEEVISION_ANALYST_MODEL", "RUPEEVISION_ANALYST_KEY"
    ))
    assisted = False
    if endpoint and model and key and urlparse(endpoint).scheme == "https":
        assisted = st.toggle("Use external language model to interpret questions",
                             help="Sends your question to the configured provider. Market answers still come from RupeeVision.")
    messages = st.session_state.setdefault("analyst_messages", [])
    for role, text in messages:
        st.chat_message(role).markdown(text)
    if question := st.chat_input("Ask about USD, EUR, JPY or GBP"):
        previous = st.session_state.get("analyst_pair", code)
        intent, pair, horizon = resolve_question(question, previous)
        if assisted:
            try:
                intent, pair, horizon = assisted_intent(question, previous, endpoint, model, key)
            except (*DASHBOARD_ERRORS, IndexError):
                st.caption("The language service was unavailable. Using local query matching.")
        if intent == "unsupported" and re.search(r"\b(?:and|what about|how about)\b", question, re.I):
            intent = st.session_state.get("analyst_intent", intent)
            if not re.search(r"\b(?:1|7|30)\b", question):
                horizon = st.session_state.get("analyst_horizon", horizon)
        try:
            with st.spinner("Checking the source data…"):
                answer = analyst_answer(intent, pair, horizon)
        except DASHBOARD_ERRORS:
            answer = "The requested data source is unavailable right now."
        if intent != "unsupported":
            st.session_state.update(analyst_pair=pair, analyst_intent=intent, analyst_horizon=horizon)
        messages.extend([("user", question), ("assistant", answer)])
        del messages[:-20]
        st.chat_message("user").text(question)
        st.chat_message("assistant").markdown(answer)
