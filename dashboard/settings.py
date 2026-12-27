"""Choices for this visit, and what this server is running."""

from html import escape

import streamlit as st

from aegis.config import Settings
from dashboard import parts
from dashboard.state import PROVIDERS, load_history, topics

settings = Settings.from_env()
parts.heading("Settings", "Choices here apply to your visit only.")

with st.container(border=True, key="claim-settings"):
    st.slider(
        "Passages compared with each claim",
        1,
        8,
        key="top_k",
        persist_state="session",
        help="More passages can find evidence that fewer would miss, but each check takes longer.",
    )
    st.caption("The published test results use 4.")
    st.toggle("Keep my checks in Verification History", key="keep", persist_state="session")

st.subheader("Model providers", anchor=False)
rows = "".join(
    f"<tr><td>{escape(name)}</td><td>{escape(settings.model_of(key).split('/')[-1])}</td>"
    f"<td>{'Enabled' if key in settings.enabled_providers else 'Not enabled'}</td></tr>"
    for key, name in PROVIDERS.items()
)
st.html(f'<div class="ae-card ae-table words"><table><tr><th>Provider</th><th>Model</th><th>Status</th></tr>{rows}</table></div>')
with st.expander("How to enable another provider"):
    st.markdown(
        """The owner of the server sets this, not visitors. List the providers to offer in the server's settings:

```toml
AEGIS_PROVIDERS = "openvino,anthropic"
```

- **Claude** also needs `ANTHROPIC_API_KEY`. Every visitor's checks are then charged to that key, so set a spending limit first.
- **Open model, full size** needs more memory than a free server has. Use it on your own computer."""
    )

st.subheader("This server", anchor=False)
names = topics()
facts = {
    "Claim checker": "Language model" if settings.labeler == "llm" else "Published and trained checkers together" if settings.checker_weights else "Published checker",
    "Search model": settings.embedder.split("/")[-1],
    "Documents": f"{len(names)} Wikipedia articles from the SQuAD dataset" if names and settings.corpus == Settings().corpus else settings.corpus.rsplit("/", 1)[-1],
    "History": "Supabase database" if load_history() else "Kept until you close the page (no database connected)",
}
body = "".join(f"<tr><td>{name}</td><td>{escape(value)}</td></tr>" for name, value in facts.items())
st.html(f'<div class="ae-card ae-table words"><table>{body}</table></div>')
if names:
    with st.expander(f"All {len(names)} topics"):
        st.text(", ".join(names))
