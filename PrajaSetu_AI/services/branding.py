from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

# Colours that native theming (.streamlit/config.toml) does not cover.
PALETTES = {
    "light": {"card": "#ffffff", "line": "#e6e1d6", "muted": "#6b6a63", "active": "#ece7da",
              "shadow": "rgba(60,50,30,.10)", "glow": "rgba(244,156,60,.16)"},
    "dark": {"card": "#30302e", "line": "#45443f", "muted": "#aaa79d", "active": "#3a3935",
             "shadow": "rgba(0,0,0,.35)", "glow": "rgba(244,156,60,.10)"},
}


def apply_branding() -> None:
    mode = "dark" if st.context.theme.type == "dark" else "light"
    c = PALETTES[mode]
    st.markdown(f"""
    <style>
    :root{{--card:{c['card']};--line:{c['line']};--muted:{c['muted']};--active:{c['active']};--shadow:{c['shadow']};}}
    [data-testid="stHeader"]{{background:transparent;}}
    [data-testid="stMainBlockContainer"]{{max-width:780px;padding-top:3rem;}}
    [data-testid="stSidebar"]{{border-right:1px solid var(--line);}}
    [data-testid="stSidebar"] [class*="st-key-nav_"] button{{justify-content:flex-start;background:transparent;border:0;}}
    [data-testid="stSidebar"] [class*="st-key-nav_"] button>div{{justify-content:flex-start;}}
    [data-testid="stSidebar"] [class*="st-key-nav_"] button:hover,
    [data-testid="stSidebar"] [class*="_active"] button{{background:var(--active);}}

    /* Claude-style composer */
    [data-testid="stChatInput"]>div{{background:var(--card);border:1px solid var(--line);border-radius:24px;box-shadow:0 8px 30px var(--shadow);padding:6px 8px;}}
    [data-testid="stChatInput"]>div>div{{background:transparent;border:0;}}
    [data-testid="stChatInput"]>div:focus-within{{border-color:#e8893a;box-shadow:0 8px 34px {c['glow']},0 0 0 3px {c['glow']};}}
    [data-testid="stChatInput"] textarea{{font-size:1.02rem;}}
    .st-key-hero_composer [data-testid="stChatInput"] textarea{{min-height:64px;}}

    .ps-hero{{text-align:center;padding:2vh 0 .6rem;}}
    .ps-hero img{{width:190px;max-width:60%;margin-bottom:.4rem;}}
    .ps-hero h1{{font-family:Georgia,'Noto Serif',serif;font-weight:500;font-size:clamp(1.7rem,4vw,2.45rem);line-height:1.25;padding:.2rem 0;}}
    .ps-hero p{{color:var(--muted);font-size:.93rem;max-width:560px;margin:.3rem auto 0;}}
    .st-key-chips button{{border-radius:999px;background:var(--card);border:1px solid var(--line);min-height:2.3rem;}}
    .st-key-chips button:hover{{border-color:#e8893a;transform:translateY(-1px);transition:.15s;}}
    .ps-note{{text-align:center;color:var(--muted);font-size:.74rem;margin:2rem auto 0;max-width:560px;}}

    [data-testid="stChatMessage"]{{background:transparent;}}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarCustom"],[data-testid="stChatMessageAvatarUser"]){{border-radius:16px;}}
    div[data-testid="stMetric"]{{background:var(--card);border:1px solid var(--line);padding:12px 14px;border-radius:14px;}}
    .ps-heading{{border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:18px;}}
    .ps-heading small{{color:#d97a2b;font-weight:700;letter-spacing:.14em;text-transform:uppercase;}}
    .ps-heading h1{{font-family:Georgia,serif;font-weight:500;font-size:2rem;padding:.3rem 0;}}
    .ps-heading p{{color:var(--muted);margin:0;}}
    </style>
    """, unsafe_allow_html=True)


@lru_cache(maxsize=2)
def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def render_hero(mark: Path, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='ps-hero'><img src='{_data_uri(mark)}' alt='PrajaSetu AI'>"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def render_page_heading(kicker: str, title: str, text: str) -> None:
    st.markdown(f"<div class='ps-heading'><small>{kicker}</small><h1>{title}</h1><p>{text}</p></div>",
                unsafe_allow_html=True)
