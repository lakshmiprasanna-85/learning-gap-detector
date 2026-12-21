import streamlit as st

from agent import llm, storage
from agent.agent import GapDetectorAgent

st.set_page_config(page_title="Learning Gap Detector", page_icon="🧭")

ICON = {"solid": "🟢", "shaky": "🟡", "weak": "🔴", "untested": "⚪"}
COLOR = {"solid": "#2e7d32", "shaky": "#f9a825", "weak": "#c62828", "untested": "#757575"}


def cname(agent, cid):
    return agent.concepts[cid]["name"]


def legend():
    st.caption("🟢 solid   ·   🟡 shaky   ·   🔴 weak   ·   ⚪ not tested")


def gap_map_dot(agent):
    """Graphviz description of the concept graph, coloured by mastery status."""
    lines = [
        "digraph G {",
        "rankdir=LR;",
        'node [shape=box, style="rounded,filled", fontcolor=white, fontname=Helvetica, margin="0.2,0.1"];',
    ]
    for cid, c in agent.concepts.items():
        status = agent.tracker.status(cid)
        label = c["name"].replace('"', "'")
        lines.append(f'"{cid}" [label="{label}", fillcolor="{COLOR[status]}"];')
        for p in c["prerequisites"]:
            lines.append(f'"{p}" -> "{cid}";')
    lines.append("}")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Screens
# ----------------------------------------------------------------------
def start_screen():
    st.write("Find out *why* you are stuck, not just what you got wrong.")
    topic = st.text_input("What are you studying?", value="Python basics")
    st.caption("Demo mode: only 'Python basics' has sample questions until the Gemini part is connected.")

    if st.button("Start diagnostic", disabled=not topic.strip()):
        try:
            st.session_state.agent = GapDetectorAgent(topic.strip())
            st.session_state.feedback = None
            st.rerun()
        except Exception as e:
            st.error(f"Could not start: {e}")


def quiz_screen(agent):
    fb = st.session_state.get("feedback")

    # Show the result of the last answer first
    if fb:
        if fb["correct"]:
            st.success("Correct! ✅")
        else:
            st.error(f"Not quite. The correct answer is: {fb['correct_answer']}")
        if fb["explanation"]:
            st.info(fb["explanation"])
        if st.button("Next"):
            st.session_state.feedback = None
            st.rerun()
        return

    q = agent.get_question()
    if q is None:
        st.rerun()      # the phase just changed (e.g. diagnostic finished)
        return

    label = "Diagnostic" if agent.phase == "diagnostic" else "Re-test"
    done = sum(1 for h in agent.history if h["phase"] == agent.phase)
    st.caption(f"{label} · question {done + 1} · concept: {cname(agent, q['concept_id'])}")

    st.subheader(q["question"])
    choice = st.radio("Pick one:", q["options"], index=None, key=f"radio_{q['id']}")

    if st.button("Submit", disabled=choice is None):
        st.session_state.feedback = agent.submit_answer(choice)
        st.rerun()


def report_screen(agent):
    rep = agent.report()

    st.header("Your gap map")
    legend()
    st.graphviz_chart(gap_map_dot(agent))
    st.caption("Arrows point from a prerequisite to the concept that builds on it.")

    if not rep["weak"]:
        st.success("No gaps found. Nice work!")
    else:
        st.subheader("Root gaps: fix these first")
        for cid in rep["roots"]:
            st.error(f"🔴 {cname(agent, cid)}")
            st.write(llm.explain_concept(cname(agent, cid), "root gap"))

        if rep["downstream"]:
            st.subheader("Weak because of the gaps above")
            for cid, causes in rep["downstream"].items():
                names = ", ".join(cname(agent, c) for c in causes)
                st.warning(f"{cname(agent, cid)} is likely weak because of: {names}")

    if rep["inferred"]:
        names = ", ".join(cname(agent, c) for c in rep["inferred"])
        st.caption(f"Assumed solid because you answered a harder question correctly: {names}")

    col1, col2 = st.columns(2)
    with col1:
        if rep["weak"] and st.button("Practice my gaps (re-test)"):
            agent.start_retest()
            st.session_state.feedback = None
            st.rerun()
    with col2:
        if st.button("Start over"):
            st.session_state.clear()
            st.rerun()


def final_screen(agent):
    if not agent.saved:
        try:
            storage.save_session(agent)
        except Exception:
            pass        # saving is a bonus, never crash the app for it
        agent.saved = True

    st.header("Re-test results")
    legend()
    st.graphviz_chart(gap_map_dot(agent))

    st.subheader("Did the gaps close?")
    for cid, before in agent.before.items():
        if before["status"] != "weak":
            continue
        after = agent.tracker.status(cid)
        line = f"**{cname(agent, cid)}**: {ICON['weak']} → {ICON[after]}"
        if after == "solid":
            st.success(f"{line}  Gap closed ✅")
        elif after == "shaky":
            st.info(f"{line}  Improving. One more correct answer would close it.")
        else:
            st.warning(f"{line}  Still weak. Worth another look.")

    if st.button("Start over"):
        st.session_state.clear()
        st.rerun()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
st.title("🧭 Learning Gap Detector")

if "agent" not in st.session_state:
    start_screen()
else:
    agent = st.session_state.agent
    if agent.phase in ("diagnostic", "retest"):
        quiz_screen(agent)
    elif agent.phase == "report":
        report_screen(agent)
    else:
        final_screen(agent)
