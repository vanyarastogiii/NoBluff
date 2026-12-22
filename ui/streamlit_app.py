"""NoBluff chat UI. Talks to the FastAPI backend over HTTP.

    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")  # not "localhost": on Windows it can resolve to IPv6 first
TIMEOUT = httpx.Timeout(180.0, connect=5.0)
EXAMPLES = [
    "What is the default number of trees in RandomForestClassifier?",
    "Does KFold shuffle the data by default?",
    "How do I keep class proportions when I split data into train and test sets?",
    "Is `KMeans(n_cluster=3)` correct?",
]

st.set_page_config(page_title="NoBluff", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
def api(method: str, path: str, **kwargs):
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError as e:
        st.error(f"Can't reach the NoBluff backend at {API_URL}. Is it running? ({type(e).__name__})")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(detail)
    return r.json()


def send_feedback(message_id: int, key: str):
    value = st.session_state.get(key)
    try:
        api("POST", "/feedback", json={"message_id": message_id, "rating": value})
    except RuntimeError:
        pass


def init_state():
    for k, v in {"session_id": None, "messages": [], "pending": None}.items():
        st.session_state.setdefault(k, v)


def message_from_api(m: dict) -> dict:
    extra = m.get("extra") or {}
    return {"role": m["role"], "content": m["content"], "id": m.get("id"), "rating": m.get("rating"), **extra}


def load_session(sid: str):
    st.session_state.session_id = sid
    st.session_state.messages = [message_from_api(m) for m in api("GET", f"/sessions/{sid}/messages")]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_checks(m: dict):
    q_issues = m.get("question_issues") or []
    if q_issues:
        st.warning("**Checked your question** against the installed scikit-learn:\n\n"
                   + "\n".join(f"- {issue_text(i)}" for i in q_issues))
    final = m.get("api_issues") or []
    draft = m.get("draft_issues") or []
    if final:
        st.error("**NoBluff check:** this answer still mentions things that don't exist:\n\n"
                 + "\n".join(f"- {issue_text(i)}" for i in final))
    elif draft:
        st.caption(f"🛡️ Caught and fixed {len(draft)} made-up API{'s' if len(draft) > 1 else ''} in the first draft: "
                   + ", ".join(f"`{i['name']}`" for i in draft))


def render_code_run(m: dict):
    run = m.get("code_run")
    if m.get("draft_code_error") and run and run.get("status") == "ok":
        st.caption(f"🛡️ The first draft's code crashed (`{m['draft_code_error'][:120]}`); NoBluff fixed it.")
    if not run:
        return
    status, msg = run.get("status"), run.get("message", "")
    if status == "ok":
        st.success("▶️ **Ran the example code on sample data:** no errors.", icon="✅")
        if run.get("output"):
            with st.expander("Show output"):
                st.code(run["output"], language="text")
    elif status == "error":
        st.error(f"▶️ **The example code failed when run:** `{msg}`")
    elif status == "timeout":
        st.warning(f"▶️ The example code took too long to run. {msg}")
    elif status == "needs_data":
        st.info(f"▶️ Couldn't run the example here: it {msg}.")
    else:
        st.caption(f"▶️ {msg}")


def issue_text(i: dict) -> str:
    sugg = i.get("suggestions") or []
    return i["message"] + (f" Did you mean {', '.join(f'`{s}`' for s in sugg)}?" if sugg else "")


def render_sources(m: dict):
    if m.get("refused"):
        st.caption("🔎 Not answered: nothing in the docs, source code or issues supports an answer.")
        return
    cites = m.get("citations") or []
    if not cites:
        st.caption("⚠️ No source was cited for this answer. Treat it with caution.")
        return
    st.markdown("**Sources**  \n" + "  \n".join(f"[{c['n']}] {c['badge']} · [{c['title']}]({c['url']})" for c in cites))
    with st.expander("Show source text"):
        for c in cites:
            st.markdown(f"**[{c['n']}] {c['title']}**")
            st.code(c["text"][:2500], language="text")


def render_message(m: dict, idx: int):
    with st.chat_message(m["role"], avatar="🛡️" if m["role"] == "assistant" else None):
        st.markdown(m["content"])
        if m["role"] != "assistant":
            return
        if m.get("standalone_question") and m.get("question") and m["standalone_question"] != m["question"]:
            st.caption(f"Searched for: _{m['standalone_question']}_")
        render_checks(m)
        render_code_run(m)
        render_sources(m)
        if m.get("id"):
            key = f"fb_{m['id']}"
            if key not in st.session_state and m.get("rating") is not None:
                st.session_state[key] = m["rating"]
            st.feedback("thumbs", key=key, on_change=send_feedback, args=(m["id"], key))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
init_state()
health = api("GET", "/health")

with st.sidebar:
    st.title("🛡️ NoBluff")
    st.caption(f"scikit-learn {health['sklearn_version']} · {health['chunks']:,} sources indexed · "
               f"{health['retrieval_mode']} search" + (" + re-ranking" if health["reranker"] else "")
               + (" · runs example code" if health.get("run_code") else ""))
    if not health["llm_configured"]:
        st.warning("No LLM API key set. Add LLM_API_KEY to .env and restart the backend.")

    st.subheader("Try these")
    for q in EXAMPLES:
        if st.button(q, key=f"ex_{q}", width="stretch"):
            st.session_state.pending = q

    st.subheader("Chats")
    if st.button("➕ New chat", width="stretch"):
        st.session_state.session_id, st.session_state.messages = None, []
        st.rerun()
    for s in api("GET", "/sessions")[:15]:
        label = ("▶ " if s["id"] == st.session_state.session_id else "") + s["title"]
        if st.button(label, key=f"s_{s['id']}", width="stretch"):
            load_session(s["id"])
            st.rerun()

    stats = api("GET", "/stats")
    st.divider()
    pos = f"{stats['positive_rate']:.0%} 👍" if stats["positive_rate"] is not None else "no ratings yet"
    st.caption(f"{stats['questions']} questions asked · {pos} · {stats['made_up_apis_caught']} made-up APIs caught")


# --------------------------------------------------------------------------- #
# Main chat
# --------------------------------------------------------------------------- #
st.header("Ask anything about scikit-learn")
st.caption("Answers come only from the official docs, source code and GitHub issues, with a link for every fact. "
           "Code is checked against the real library and run on sample data. If NoBluff doesn't know, it says so.")

with st.expander("🛡️ Check your own code for made-up scikit-learn APIs"):
    code = st.text_area("Paste Python code (for example something an AI assistant gave you):", height=150,
                        placeholder="from sklearn.ensemble import RandomForestClassifier\n"
                                    "clf = RandomForestClassifier(learning_rate=0.1)")
    if st.button("Check code", type="primary") and code.strip():
        try:
            found = api("POST", "/check", json={"code": code})
        except RuntimeError as e:
            st.error(str(e))
        else:
            if found["issues"]:
                st.error(f"Found {len(found['issues'])} problem(s) for scikit-learn {found['sklearn_version']}:\n\n"
                         + "\n".join(f"- {i['text']}" for i in found["issues"]))
            else:
                st.success(f"Every scikit-learn name, parameter and method exists in {found['sklearn_version']}.")

for i, m in enumerate(st.session_state.messages):
    render_message(m, i)

question = st.chat_input("e.g. How do I keep class proportions in train_test_split?") or st.session_state.pending
if question:
    st.session_state.pending = None
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, len(st.session_state.messages) - 1)
    with st.chat_message("assistant", avatar="🛡️"):
        with st.spinner("Searching the docs, code and issues..."):
            try:
                res = api("POST", "/ask", json={"question": question, "session_id": st.session_state.session_id})
            except RuntimeError as e:
                st.error(str(e))
                st.stop()
    st.session_state.session_id = res["session_id"]
    st.session_state.messages.append({**res, "role": "assistant", "content": res["answer"],
                                      "id": res["message_id"], "question": question})
    st.rerun()
