import streamlit as st


def apply_branding(*args, **kwargs):
    """Apply basic page styling/branding."""
    pass


def render_hero(title="", subtitle="", *args, **kwargs):
    """Render the hero section at the top of the app."""
    if title:
        st.title(title)
    if subtitle:
        st.caption(subtitle)


def render_page_heading(title="", *args, **kwargs):
    """Render a section or page heading."""
    if title:
        st.subheader(title)