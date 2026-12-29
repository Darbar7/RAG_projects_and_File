# AP & TS Scholarship Assistant

1. Copy your Drive folder `AP_AND_TS` contents into `data/`. State folders must be named
   `AP`, `TS`, `AP_...`, `TS_...` or contain "Andhra Pradesh" / "Telangana".
2. Run locally: `pip install -r requirements.txt`, copy `.streamlit/secrets.toml.example`
   to `.streamlit/secrets.toml`, add your key, then `streamlit run app.py`.
3. Deploy: push this folder to GitHub (never push `secrets.toml`). On share.streamlit.io,
   create an app, choose `app.py`, and paste the two secret lines under Advanced settings.
