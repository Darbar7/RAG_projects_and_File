import base64, os, zipfile
from pathlib import Path

import folium
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).parent
st.set_page_config(page_title="Rayalaseema Tourism AI", page_icon="🛕", layout="wide")

# name, district, type, latitude, longitude (approximate), note
PLACES = [
    ("Tirumala Venkateswara Temple", "Tirupati", "Temple", 13.6833, 79.3474, "Hill shrine of Lord Venkateswara"),
    ("Srikalahasti Temple", "Tirupati", "Temple", 13.7497, 79.6984, "Shiva temple on the Swarnamukhi"),
    ("Chandragiri Fort", "Tirupati", "Fort", 13.5867, 79.3070, "Vijayanagara-era fort and palace"),
    ("Talakona Waterfalls", "Tirupati", "Nature", 13.8106, 79.2130, "Forest waterfall"),
    ("Kanipakam Temple", "Chittoor", "Temple", 13.2780, 79.0350, "Vinayaka temple"),
    ("Horsley Hills", "Annamayya", "Nature", 13.6600, 78.3970, "Hill station"),
    ("Gandikota", "YSR Kadapa", "Fort", 14.8150, 78.2850, "Fort above the Pennar gorge"),
    ("Vontimitta Temple", "YSR Kadapa", "Temple", 14.3930, 79.0300, "Kodandarama Swamy temple"),
    ("Belum Caves", "Nandyal", "Nature", 15.1025, 78.1115, "Limestone cave system"),
    ("Ahobilam", "Nandyal", "Temple", 15.1333, 78.7333, "Narasimha shrines in the Nallamala hills"),
    ("Srisailam", "Nandyal", "Temple", 16.0740, 78.8680, "Mallikarjuna Jyotirlinga"),
    ("Yaganti", "Nandyal", "Temple", 15.3500, 78.1400, "Uma Maheswara temple"),
    ("Mantralayam", "Kurnool", "Temple", 15.9410, 77.4270, "Raghavendra Swamy Matha"),
    ("Konda Reddy Buruju", "Kurnool", "Fort", 15.8330, 78.0400, "Landmark tower in Kurnool city"),
    ("Oravakal Rock Garden", "Kurnool", "Nature", 15.6830, 78.1670, "Natural rock formations"),
    ("Lepakshi", "Sri Sathya Sai", "Heritage", 13.8019, 77.6094, "Veerabhadra temple and monolithic Nandi"),
    ("Puttaparthi", "Sri Sathya Sai", "Heritage", 14.1650, 77.8110, "Prasanthi Nilayam ashram"),
    ("Gooty Fort", "Anantapur", "Fort", 15.1210, 77.6340, "Hill fort"),
]
DF = pd.DataFrame(PLACES, columns=["Place", "District", "Type", "lat", "lon", "About"])
COLORS = {"Temple": "#C2410C", "Fort": "#7F1D1D", "Nature": "#15803D", "Heritage": "#1D4ED8"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+Tammudu+2:wght@600;800&family=Hind+Guntur:wght@400;600&display=swap');
html, body, p, label, button, input {font-family:'Hind Guntur',sans-serif}
h1,h2,h3 {font-family:'Baloo Tammudu 2',sans-serif !important}
.block-container {padding-top:3.5rem; padding-bottom:5rem}
.hero {display:flex; align-items:center; justify-content:space-between; gap:16px; padding:18px 26px;
  border-radius:18px; border-bottom:8px solid #F4B728; color:#fff;
  background:linear-gradient(110deg,#5B1A10,#8C2F1B 55%,#0F5E5A)}
.hero h1 {color:#fff; margin:0; padding:0; font-size:clamp(1.3rem,3vw,2.4rem)}
.hero p {margin:0; opacity:.92}
.hero img, .badge {width:84px; height:84px; object-fit:contain; flex:none}
.badge {border-radius:50%; background:#fff; color:#8C2F1B; display:grid; place-items:center; font:800 2rem 'Baloo Tammudu 2'}
[data-testid="stMetric"] {background:#fff; border-left:6px solid #8C2F1B; border-radius:8px; padding:10px 16px}
.mark {position:fixed; left:0; right:0; bottom:0; z-index:999; text-align:center; padding:8px;
  background:#1F2A2E; color:#F4B728; font-size:.85rem; letter-spacing:.03em}
@media(max-width:600px){.hero img,.badge{width:48px;height:48px;font-size:1.1rem}}
</style>""", unsafe_allow_html=True)


def img(path, fallback):
    if not path.exists():
        return f'<div class="badge">{fallback}</div>'
    mime = "svg+xml" if path.suffix == ".svg" else "png"
    return f'<img alt="{fallback} logo" src="data:image/{mime};base64,{base64.b64encode(path.read_bytes()).decode()}">'


st.markdown(f"""<div class="hero">{img(ROOT / "assets/ap_logo.png", "AP")}
<div style="text-align:center"><h1>Rayalaseema Tourism AI Assistant</h1>
<p>రాయలసీమ పర్యాటకం: temples, forts, caves and hills of Andhra Pradesh</p></div>
{img(ROOT / "assets/rayalaseema_logo.svg", "RS")}</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Plan your visit")
    language = st.selectbox("Answer language", ["English", "Telugu", "Hindi"])
    district = st.selectbox("District", ["All"] + sorted(DF.District.unique()))
    types = st.multiselect("Place type", list(COLORS), default=list(COLORS))
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
    st.caption("Confirm timings and ticket prices with the official authority before you travel.")

view = DF[DF.Type.isin(types)]
if district != "All":
    view = view[view.District == district]

for col, (label, value) in zip(st.columns(4), [
        ("Places shown", len(view)), ("Districts", view.District.nunique()),
        ("Place types", view.Type.nunique()), ("Answer languages", 3)]):
    col.metric(label, value)


@st.cache_resource(show_spinner="Building the search index (first question only)...")
def get_index():
    import rag_core as rag
    for z in rag.DATA_DIR.glob("*.zip"):
        zipfile.ZipFile(z).extractall(rag.DATA_DIR)
    return rag.Index(rag.E5Embeddings(), rag.DATA_DIR)


def ask(question):
    st.session_state.messages.append(("user", question))
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
        import rag_core as rag
        with st.spinner("Searching the tourism documents..."):
            text, sources = rag.answer(get_index(), rag.get_llm(), question, language,
                                       None if district == "All" else district)
        if sources:
            text += "\n\n**Sources**\n" + "\n".join(f"- {s}" for s in sources)
    except Exception as e:
        print(e)
        text = "I couldn't answer. Check the GROQ_API_KEY secret and the files in data/, then try again."
    st.session_state.messages.append(("assistant", text))


st.session_state.setdefault("messages", [])
map_tab, chat_tab, list_tab = st.tabs(["🗺️ Map", "💬 Ask the assistant", "📊 Places and insights"])

with map_tab:
    if view.empty:
        st.info("No places match. Pick another district or place type.")
    else:
        m = folium.Map(tiles="CartoDB voyager")
        for p in view.itertuples():
            link = f"https://www.google.com/maps/dir/?api=1&destination={p.lat},{p.lon}"
            html = f'<b>{p.Place}</b><br>{p.About}<br><i>{p.District}</i><br><a href="{link}" target="_blank">Get directions</a>'
            pin = f'<svg width="28" height="38" viewBox="0 0 28 38"><path d="M14 0C6 0 0 6 0 14c0 10 14 24 14 24s14-14 14-24C28 6 22 0 14 0z" fill="{COLORS[p.Type]}" stroke="#fff" stroke-width="2"/><circle cx="14" cy="14" r="5" fill="#fff"/></svg>'
            folium.Marker([p.lat, p.lon], tooltip=p.Place, popup=folium.Popup(html, max_width=260),
                          icon=folium.DivIcon(html=pin, icon_size=(28, 38), icon_anchor=(14, 38))).add_to(m)
        m.fit_bounds([[view.lat.min() - .1, view.lon.min() - .1], [view.lat.max() + .1, view.lon.max() + .1]])
        clicked = st_folium(m, height=520, use_container_width=True, key=f"map-{district}-{'-'.join(types)}",
                            returned_objects=["last_object_clicked_tooltip"])
        st.markdown(" &nbsp; ".join(f'<span style="color:{c}">●</span> {t}' for t, c in COLORS.items()), unsafe_allow_html=True)
        name = (clicked or {}).get("last_object_clicked_tooltip")
        if name and st.button(f"Ask about {name}", type="primary"):
            ask(f"Tell me about {name} and how to plan a visit.")
            st.success("Your answer is ready in the Ask the assistant tab.")

with chat_tab:
    box = st.container(height=440)
    quick = None
    ideas = ["Suggest a 3-day temple tour", "History of Gandikota", "బెలుం గుహలు ఎక్కడ ఉన్నాయి?"]
    for col, idea in zip(st.columns(3), ideas):
        if col.button(idea, width="stretch"):
            quick = idea
    question = st.chat_input("Ask in English, తెలుగు or हिन्दी") or quick
    if question:
        ask(question)
    with box:
        if not st.session_state.messages:
            st.write("Ask about any place, or start with one of the suggestions below.")
        for role, text in st.session_state.messages:
            st.chat_message(role).markdown(text)

with list_tab:
    if not view.empty:
        left, right = st.columns(2)
        counts = view.groupby(["District", "Type"]).size().reset_index(name="Places")
        left.plotly_chart(px.bar(counts, x="Places", y="District", color="Type", orientation="h",
                                 color_discrete_map=COLORS, title="Places by district"), width="stretch")
        right.plotly_chart(px.pie(view, names="Type", hole=.6, color="Type",
                                  color_discrete_map=COLORS, title="What you can see"), width="stretch")
    st.dataframe(view[["Place", "District", "Type", "About"]], hide_index=True, width="stretch")
    st.download_button("Download this list (CSV)", view.to_csv(index=False), "rayalaseema_places.csv")

st.markdown('<div class="mark">Creators: DARBAR.N (GEN AI ENG) | SANDEEP . N (GEN AI ENG)</div>', unsafe_allow_html=True)