"""Dashboard styling helpers."""

from __future__ import annotations

import streamlit as st


def apply_styles() -> None:
    """Apply lightweight professional styling to Streamlit app."""

    st.markdown(
        """
<style>
:root {
  --bg: #ffffff;
  --text: #0f172a;
  --subtle: #475569;
  --card: #f8fafc;
  --border: #e2e8f0;
}
.stApp {
  background: var(--bg);
  color: var(--text);
}
h1, h2, h3 {
  color: var(--text);
  letter-spacing: 0.01em;
}
p, li {
  color: var(--subtle);
}
div[data-testid="stMetric"] {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 14px;
}
section[data-testid="stSidebar"] {
  border-right: 1px solid var(--border);
}
</style>
""",
        unsafe_allow_html=True,
    )
