"""Results of the saved test runs, read from results/."""

import json
from collections import Counter

import streamlit as st

from aegis.config import ROOT
from aegis.schemas import Label
from dashboard import parts

MODES = {"test": "Answers from memory", "test-grounded": "With documents"}
CHECKERS = {"trained": "Trained checker", "published": "Published checker"}

LIMITS = """- **It only knows its documents.** Every test question has its answer somewhere in them. Real questions often won't, and then an answer can't be confirmed.
- **Some corrections are wrong.** With the trained checker, 9 of the 93 changed answers ended up wrong.
- **It also doubts right answers.** 5 of the 22 answers that were right from memory had a claim flagged.
- **The false correction rate from memory is rough,** because the model got only 22 of the 176 questions right on its own.
- **Reading first works better.** Giving the model the documents before it answers beats checking afterwards, and is faster.
- **One small model was tested,** Qwen2.5-1.5B compressed to 4 bits, on a 4-core CPU. Claude is supported but has not been evaluated.
- **Grading is automatic.** An answer counts as right if it contains an accepted answer, so a lucky mention can count and a different wording can be missed."""


@st.cache_data
def read(name: str) -> dict | None:
    path = ROOT / "results" / name / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({part / whole:.1%})" if whole else "none"


parts.heading("Evaluation Dashboard", "Does verification make answers better? Measured on 176 questions kept apart from training and tuning.")
with st.container(horizontal=True, gap="medium"):
    mode = st.segmented_control("What was checked", list(MODES), format_func=MODES.get, default="test", required=True)
    checker = st.segmented_control("Claim checker", list(CHECKERS), format_func=CHECKERS.get, default="trained", required=True)
m = read(f"{mode}-{checker}")
if m is None:
    st.info("This test run is not in the results folder. The README explains how to run it.")
    st.stop()

right = round(m["accuracy_before"] * m["questions"])
low, high = m["accuracy_change_ci95"]
parts.stats(
    parts.stat("Accuracy change", f"{m['accuracy_change'] * 100:+.1f} points", f"95% interval {low * 100:+.1f} to {high * 100:+.1f}"),
    parts.stat("Wrong answers fixed", str(m["wrong_answers_fixed"]), f"of {m['questions'] - right}"),
    parts.stat("False correction rate", f"{m['false_correction_rate']:.1%}", f"{m['right_answers_broken']} of {right} right answers became wrong"),
    parts.stat("Time to verify", f"{m['verify_seconds_median']:.1f} s", f"median; 95% took at most {m['verify_seconds_p95']:.1f} s"),
)
rows = [("Before verification", m["accuracy_before"], False), ("After verification", m["accuracy_after"], True)]
if mode == "test":
    rows.append(("Given the documents first, unverified", m["accuracy_grounded"], False))
st.html(f'<div class="ae-card"><h3>Share of {m["questions"]} questions answered correctly</h3>{parts.bars(rows)}</div>')
if low <= 0 or m["mcnemar_p"] > 0.05:
    st.caption(f"This change is too small to be sure of on {m['questions']} questions (p = {m['mcnemar_p']:.2f}).")
parts.distribution(Counter({Label(name): count for name, count in m["claims"].items()}), "Claim status in this test")

both = {name: found for name in CHECKERS if (found := read(f"{mode}-{name}"))}
if len(both) == 2:
    measures = [
        ("Right after verification", lambda r: f"{r['accuracy_after']:.1%}"),
        ("Wrong answers flagged", lambda r: f"{r['flag_recall']:.1%}"),
        ("Right answers flagged", lambda r: f"{r['false_flag_rate']:.1%}"),
        ("Changed answers that ended up right", lambda r: share(round(r["changed_answers_right"] * r["answers_changed"]), r["answers_changed"])),
        ("Right answers broken", lambda r: share(r["right_answers_broken"], round(r["accuracy_before"] * r["questions"]))),
        ("Median time to verify", lambda r: f"{r['verify_seconds_median']:.1f} s"),
    ]
    head = "".join(f"<th>{CHECKERS[name]}</th>" for name in both)
    body = "".join(f"<tr><td>{name}</td>" + "".join(f"<td>{value(r)}</td>" for r in both.values()) + "</tr>" for name, value in measures)
    st.html(
        f'<div class="ae-card"><h3>Did training the checker help?</h3><div class="ae-table"><table><tr><th>{MODES[mode]}</th>{head}</tr>{body}</table></div></div>'
    )

st.subheader("Limits", anchor=False)
st.markdown(LIMITS)
with st.expander("Full report of this test"):
    st.markdown((ROOT / "results" / f"{mode}-{checker}" / "report.md").read_text(encoding="utf-8"))
