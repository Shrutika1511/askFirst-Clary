"""
AskFirst — AI Health Clarity Platform
Streamlit UI: Pattern Detection + Conversational Interface
"""

import json
import time
import streamlit as st
from reasoning_engine import (
    load_dataset,
    get_user_ids,
    get_user,
    format_user_history,
    build_full_context,
    detect_patterns_stream,
    detect_all_patterns_stream,
    chat_with_user_stream,
    extract_json,
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AskFirst — Clary",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
:root {
    --clary-green: #2D6A4F;
    --clary-light: #B7E4C7;
    --clary-accent: #52B788;
    --surface: #F8FAF9;
    --text: #1B1F2A;
}

/* Main background */
.stApp { background: var(--surface); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1B4332 0%, #2D6A4F 100%);
}
[data-testid="stSidebar"] * { color: #D8F3DC !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label { color: #B7E4C7 !important; }

/* Cards */
.pattern-card {
    background: white;
    border-radius: 14px;
    padding: 20px 24px;
    margin: 14px 0;
    border-left: 5px solid var(--clary-accent);
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.pattern-card h4 { color: var(--clary-green); margin-bottom: 6px; }
.confidence-badge {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 20px;
    font-size: 0.78em;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.vh { background: #D8F3DC; color: #1B4332; }
.h  { background: #B7E4C7; color: #2D6A4F; }
.m  { background: #FFE8A3; color: #7D5A00; }
.l  { background: #FFCCCC; color: #8B0000; }

/* Chat bubbles */
.user-bubble {
    background: #E8F5E9;
    border-radius: 16px 16px 4px 16px;
    padding: 12px 16px;
    margin: 8px 0;
    max-width: 75%;
    margin-left: auto;
    color: #1B1F2A;
}
.clary-bubble {
    background: white;
    border-radius: 16px 16px 16px 4px;
    padding: 12px 16px;
    margin: 8px 0;
    max-width: 80%;
    border: 1px solid #D8F3DC;
    color: #1B1F2A;
}
.reasoning-trace {
    background: #F0FFF4;
    border: 1px dashed #52B788;
    border-radius: 8px;
    padding: 14px;
    margin: 10px 0;
    font-size: 0.88em;
    color: #2D6A4F;
}
.section-header {
    font-size: 1.3em;
    font-weight: 700;
    color: var(--clary-green);
    border-bottom: 2px solid var(--clary-light);
    padding-bottom: 6px;
    margin: 24px 0 16px 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    return load_dataset("data.json")

dataset = load_data()
user_ids = get_user_ids(dataset)
user_map = {u["user_id"]: u for u in dataset["users"]}


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Clary")
    st.markdown("*AskFirst Health Intelligence*")
    st.markdown("---")

    mode = st.radio(
        "Mode",
        ["🔍 Pattern Detection", "💬 Conversational Interface"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Select User**")
    selected_uid = st.selectbox(
        "User",
        ["All Users"] + user_ids,
        format_func=lambda uid: (
            "🌐 All Users" if uid == "All Users"
            else f"{uid} — {user_map[uid]['name']}"
        ),
        label_visibility="collapsed",
    )

    st.markdown("---")
    if selected_uid != "All Users":
        u = user_map[selected_uid]
        st.markdown(f"**{u['name']}**")
        st.markdown(f"Age: {u.get('age', '?')} | {u.get('gender', '?')}")
        st.markdown(f"Occupation: {u.get('occupation', '?')}")
        st.markdown(f"Sessions: {len(u['conversations'])}")

    st.markdown("---")
    st.markdown("**Model:** `claude-sonnet-4-20250514`")
    st.markdown("**Strategy:** Full-history temporal flattening")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
CONF_CLASS = {
    "very_high": "vh", "very high": "vh",
    "high": "h",
    "medium": "m",
    "low": "l",
}
CONF_LABEL = {
    "very_high": "Very High", "very high": "Very High",
    "high": "High", "medium": "Medium", "low": "Low",
}

def render_pattern_card(p: dict, idx: int):
    conf_raw = p.get("confidence", "medium").lower().replace("-", "_").strip()
    cls = CONF_CLASS.get(conf_raw, "m")
    label = CONF_LABEL.get(conf_raw, conf_raw.title())

    sessions = ", ".join(p.get("sessions_involved", []))
    gap = p.get("temporal_gap_weeks", "?")

    st.markdown(f"""
    <div class="pattern-card">
        <h4>#{idx} — {p.get("title", "Unnamed Pattern")}</h4>
        <span class="confidence-badge {cls}">Confidence: {label}</span>
        &nbsp; <small>Sessions: {sessions} | Temporal gap: {gap} weeks</small>
        <hr style="margin:10px 0; border-color:#E8F5E9"/>
        <b>Cause:</b> {p.get("cause", "—")}<br>
        <b>Effect:</b> {p.get("effect", "—")}<br><br>
        <b>Temporal Reasoning:</b><br>{p.get("temporal_logic", "—")}<br><br>
        <b>Confidence Justification:</b><br>{p.get("confidence_justification", "—")}<br><br>
        <b>Contradicting Evidence:</b> {p.get("contradicting_evidence", "none found")}
    </div>
    """, unsafe_allow_html=True)


def render_reasoning_trace(trace: str):
    st.markdown(f"""
    <div class="reasoning-trace">
        <b>🧠 Reasoning Trace</b><br><br>{trace}
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODE 1 — PATTERN DETECTION
# ─────────────────────────────────────────────
if "🔍" in mode:

    st.markdown("# 🔍 Cross-Conversation Pattern Detection")
    st.markdown(
        "Clary analyses the full health timeline and surfaces causal patterns "
        "with temporal reasoning. No patterns are hardcoded."
    )

    col_run, col_info = st.columns([1, 3])
    with col_run:
        run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)
    with col_info:
        st.info(
            "Context strategy: All sessions are flattened chronologically with week-number "
            "annotations. The full history is passed in one call — no chunking — to preserve "
            "long-range temporal links (e.g. diet Week 1 → hair fall Week 6)."
        )

    if run_btn:
        if selected_uid == "All Users":
            context = build_full_context(dataset)
            st.markdown("---")
            st.markdown('<div class="section-header">Analysing all 3 users…</div>', unsafe_allow_html=True)
            raw_placeholder = st.empty()
            raw_acc = ""
            with st.spinner("Clary is reasoning across 27 sessions…"):
                for chunk in detect_all_patterns_stream(context):
                    raw_acc += chunk
                    raw_placeholder.code(raw_acc[-2000:], language="json")

            result = extract_json(raw_acc)
            raw_placeholder.empty()

            if result is None:
                st.error("Could not parse JSON. Raw output:")
                st.code(raw_acc, language="json")
            else:
                analyses = result if isinstance(result, list) else [result]
                for analysis in analyses:
                    uid = analysis.get("user_id", "Unknown")
                    uname = user_map.get(uid, {}).get("name", uid)
                    st.markdown(f'<div class="section-header">👤 {uid} — {uname}</div>', unsafe_allow_html=True)

                    if analysis.get("reasoning_trace"):
                        with st.expander("🧠 Show Reasoning Trace", expanded=False):
                            render_reasoning_trace(analysis["reasoning_trace"])

                    patterns = analysis.get("patterns", [])
                    if not patterns:
                        st.warning("No patterns detected for this user.")
                    for i, p in enumerate(patterns, 1):
                        render_pattern_card(p, i)

                    # Raw JSON expander
                    with st.expander("📄 Raw JSON Output"):
                        st.json(analysis)

        else:
            user = user_map[selected_uid]
            history = format_user_history(user)
            st.markdown("---")
            st.markdown(
                f'<div class="section-header">Analysing {user["name"]} ({selected_uid})…</div>',
                unsafe_allow_html=True,
            )

            raw_placeholder = st.empty()
            raw_acc = ""
            with st.spinner("Clary is reading the full history…"):
                for chunk in detect_patterns_stream(history):
                    raw_acc += chunk
                    raw_placeholder.code(raw_acc[-2000:], language="json")

            result = extract_json(raw_acc)
            raw_placeholder.empty()

            if result is None:
                st.error("Could not parse JSON response. Raw output:")
                st.code(raw_acc, language="json")
            else:
                analysis = result if isinstance(result, dict) else result[0]

                if analysis.get("reasoning_trace"):
                    with st.expander("🧠 Show Reasoning Trace", expanded=True):
                        render_reasoning_trace(analysis["reasoning_trace"])

                patterns = analysis.get("patterns", [])
                st.success(f"Found {len(patterns)} pattern(s)")
                for i, p in enumerate(patterns, 1):
                    render_pattern_card(p, i)

                with st.expander("📄 Raw JSON Output"):
                    st.json(analysis)

    # Show user history preview
    if selected_uid != "All Users":
        with st.expander("📋 View Raw User History (passed as context)"):
            st.text(format_user_history(user_map[selected_uid]))


# ─────────────────────────────────────────────
# MODE 2 — CONVERSATIONAL INTERFACE
# ─────────────────────────────────────────────
else:
    st.markdown("# 💬 Clary — Your Health Companion")

    if selected_uid == "All Users":
        st.warning("Please select a specific user from the sidebar to start a conversation.")
        st.stop()

    user = user_map[selected_uid]
    history = format_user_history(user)

    # Initialize session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = {}

    if selected_uid not in st.session_state.chat_history:
        st.session_state.chat_history[selected_uid] = []

    conv = st.session_state.chat_history[selected_uid]

    # Welcome message
    if not conv:
        st.markdown(f"""
        <div class="clary-bubble">
        Hi, I'm Clary 🌿 I've read through all of <b>{user['name']}'s</b> health conversations 
        ({len(user['conversations'])} sessions from Jan–Mar 2026). I can see patterns 
        across time that might not be obvious session-by-session. Ask me anything — about 
        specific symptoms, recurring issues, or what's been improving.
        </div>
        """, unsafe_allow_html=True)

    # Render conversation
    for msg in conv:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="clary-bubble">{msg["content"]}</div>', unsafe_allow_html=True)

    # Suggested questions
    if not conv:
        st.markdown("**Try asking:**")
        suggestions = [
            "What patterns have you noticed in my health data?",
            "Why do I keep getting stomach pain?",
            "Is my diet connected to any of my symptoms?",
            "What's the biggest health issue I should address?",
        ]
        cols = st.columns(2)
        for i, sug in enumerate(suggestions):
            if cols[i % 2].button(sug, key=f"sug_{i}", use_container_width=True):
                st.session_state["prefill"] = sug
                st.rerun()

    # Input
    prefill = st.session_state.pop("prefill", "")
    user_input = st.chat_input(
        f"Ask Clary about {user['name']}'s health…",
    )

    if not user_input and prefill:
        user_input = prefill

    if user_input:
        # Render user bubble
        st.markdown(f'<div class="user-bubble">{user_input}</div>', unsafe_allow_html=True)

        # Stream response
        response_placeholder = st.empty()
        full_response = ""

        with st.spinner("Clary is thinking…"):
            for chunk in chat_with_user_stream(history, conv, user_input):
                full_response += chunk
                response_placeholder.markdown(
                    f'<div class="clary-bubble">{full_response}▌</div>',
                    unsafe_allow_html=True,
                )

        response_placeholder.markdown(
            f'<div class="clary-bubble">{full_response}</div>',
            unsafe_allow_html=True,
        )

        # Save to history
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": full_response})

    # Clear chat button
    if conv:
        if st.button("🗑 Clear conversation", type="secondary"):
            st.session_state.chat_history[selected_uid] = []
            st.rerun()

    # Show context info
    with st.expander("📋 Context being used (full user history)"):
        st.text(history)
