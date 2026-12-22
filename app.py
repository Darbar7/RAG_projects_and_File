"""Login, profile, settings, privacy and OTP password reset."""
import base64, hashlib, hmac, html, io, os, re, secrets, smtplib, sqlite3, time
from email.message import EmailMessage
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

DB = Path(__file__).resolve().parent / "users.db"
WORDS = {  # English: (Hindi, Telugu)
    "Login": ("लॉग इन", "లాగిన్"), "Register": ("पंजीकरण", "నమోదు"),
    "Forgot password": ("पासवर्ड भूल गए", "పాస్‌వర్డ్ మర్చిపోయారా"),
    "Email or mobile": ("ईमेल या मोबाइल", "ఇమెయిల్ లేదా మొబైల్"),
    "Password": ("पासवर्ड", "పాస్‌వర్డ్"), "New password": ("नया पासवर्ड", "కొత్త పాస్‌వర్డ్"),
    "Current password": ("मौजूदा पासवर्ड", "ప్రస్తుత పాస్‌వర్డ్"),
    "Name": ("नाम", "పేరు"), "Gmail": ("जीमेल", "జీమెయిల్"), "Mobile number": ("मोबाइल नंबर", "మొబైల్ నంబర్"),
    "Place": ("स्थान", "ప్రాంతం"), "Photo": ("फ़ोटो", "ఫోటో"), "Profile": ("प्रोफ़ाइल", "ప్రొఫైల్"),
    "Settings": ("सेटिंग्स", "సెట్టింగ్‌లు"), "Privacy": ("गोपनीयता", "గోప్యత"),
    "Save": ("सहेजें", "సేవ్ చేయండి"), "Logout": ("लॉग आउट", "లాగ్ అవుట్"),
    "Send OTP": ("OTP भेजें", "OTP పంపండి"), "Reset password": ("पासवर्ड रीसेट करें", "పాస్‌వర్డ్ రీసెట్ చేయండి"),
    "Delete my account": ("मेरा खाता हटाएं", "నా ఖాతాను తొలగించండి"),
    "Saved": ("सहेजा गया", "సేవ్ అయింది"),
    "Wrong details or password": ("विवरण या पासवर्ड गलत है", "వివరాలు లేదా పాస్‌వర్డ్ తప్పు"),
    "Too many attempts. Try again later.": ("बहुत प्रयास हुए। बाद में कोशिश करें।", "చాలా ప్రయత్నాలు. తర్వాత ప్రయత్నించండి."),
    "Enter a valid name, email, mobile and a password of 8+ characters": ("सही नाम, ईमेल, मोबाइल और 8+ अक्षरों का पासवर्ड लिखें", "సరైన పేరు, ఇమెయిల్, మొబైల్, 8+ అక్షరాల పాస్‌వర్డ్ ఇవ్వండి"),
    "That email or mobile is already registered": ("यह ईमेल या मोबाइल पहले से पंजीकृत है", "ఈ ఇమెయిల్ లేదా మొబైల్ ఇప్పటికే నమోదైంది"),
    "Account created. Please log in.": ("खाता बन गया। लॉग इन करें।", "ఖాతా సృష్టించబడింది. లాగిన్ చేయండి."),
    "If the account exists, an OTP has been sent.": ("खाता मौजूद है तो OTP भेज दिया गया है।", "ఖాతా ఉంటే OTP పంపబడింది."),
    "Invalid or expired OTP, or password too short": ("OTP गलत या समाप्त, या पासवर्ड छोटा है", "OTP తప్పు లేదా గడువు ముగిసింది, లేదా పాస్‌వర్డ్ చిన్నది"),
    "OTP could not be sent. The service is not set up.": ("OTP नहीं भेजा जा सका। सेवा सेट नहीं है।", "OTP పంపలేకపోయాం. సేవ సెటప్ కాలేదు."),
}
lang = 0


def w(text):
    return text if lang == 0 else WORDS.get(text, (text, text))[lang - 1]


def query(sql, args=()):
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT, "
                    "email TEXT UNIQUE, mobile TEXT UNIQUE, place TEXT, photo BLOB, password TEXT)")
        rows = con.execute(sql, args).fetchall()
    con.close()
    return rows


def hashed(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return salt.hex() + ":" + digest.hex()


def matches(password, stored):
    return hmac.compare_digest(hashed(password, bytes.fromhex(stored.split(":")[0])), stored)


def clean(value):
    value = value.strip().lower()
    if "@" in value:
        return value
    digits = re.sub(r"\D", "", value)
    return "+91" + digits[-10:] if len(digits) >= 10 else digits


def find(identifier):
    value = clean(identifier)
    rows = query("SELECT * FROM users WHERE email=? OR mobile=?", (value, value))
    return rows[0] if rows else None


def valid(name, email, mobile):
    return bool(name.strip() and re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", email)
                and re.fullmatch(r"\+91[6-9]\d{9}", mobile))


@st.cache_resource
def limits():
    return {}  # shared across sessions, for rate limiting


def allowed(key, maximum, seconds=900):
    recent = [x for x in limits().get(key, []) if time.time() - x < seconds]
    limits()[key] = recent + [time.time()]
    return len(recent) < maximum


def secret(name):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except FileNotFoundError:
        return os.environ.get(name)


def send_otp(to, code):
    text = f"Your OTP is {code}. It expires in 10 minutes. Do not share it."
    if "@" in to:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = "Password reset OTP", secret("SMTP_EMAIL"), to
        msg.set_content(text)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
            server.login(secret("SMTP_EMAIL"), secret("SMTP_APP_PASSWORD"))
            server.send_message(msg)
    else:
        sid = secret("TWILIO_SID")
        requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                      auth=(sid, secret("TWILIO_TOKEN")), timeout=20,
                      data={"From": secret("TWILIO_FROM"), "To": to, "Body": text}).raise_for_status()


def current_user():
    uid = st.session_state.get("uid")
    rows = query("SELECT * FROM users WHERE id=?", (uid,)) if uid else []
    return rows[0] if rows else None


def logout():
    for key in ("uid", "messages"):
        st.session_state.pop(key, None)


def top_bar():
    user = current_user()
    if not user:
        return
    name = html.escape(user["name"])
    style = "width:44px;height:44px;border-radius:50%"
    if user["photo"]:
        avatar = f'<img style="{style};object-fit:cover" src="data:image/png;base64,{base64.b64encode(user["photo"]).decode()}">'
    else:
        avatar = (f'<div style="{style};background:#7c3aed;color:#fff;display:flex;align-items:center;'
                  f'justify-content:center;font-weight:700">{name[:1].upper()}</div>')
    st.markdown(f'<div style="display:flex;justify-content:flex-end;align-items:center;gap:10px;'
                f'margin-bottom:8px"><b>{name}</b>{avatar}</div>', unsafe_allow_html=True)


def guest_pages():
    login, register, forgot = st.tabs([w("Login"), w("Register"), w("Forgot password")])
    with login, st.form("login"):
        ident = st.text_input(w("Email or mobile"))
        password = st.text_input(w("Password"), type="password")
        if st.form_submit_button(w("Login")):
            user = find(ident)
            if not allowed("login:" + clean(ident), 5):
                st.error(w("Too many attempts. Try again later."))
            elif user and matches(password, user["password"]):
                logout()
                st.session_state.uid = user["id"]
                st.rerun()
            else:
                st.error(w("Wrong details or password"))
    with register, st.form("register"):
        name = st.text_input(w("Name"))
        email = clean(st.text_input(w("Gmail")))
        mobile = clean(st.text_input(w("Mobile number")))
        place = st.text_input(w("Place"))
        password = st.text_input(w("Password"), type="password", key="reg_pw")
        if st.form_submit_button(w("Register")):
            if not valid(name, email, mobile) or len(password) < 8:
                st.error(w("Enter a valid name, email, mobile and a password of 8+ characters"))
            else:
                try:
                    query("INSERT INTO users(name,email,mobile,place,password) VALUES(?,?,?,?,?)",
                          (name.strip(), email, mobile, place, hashed(password)))
                    st.success(w("Account created. Please log in."))
                except sqlite3.IntegrityError:
                    st.error(w("That email or mobile is already registered"))
    with forgot:
        ident = clean(st.text_input(w("Email or mobile"), key="forgot_id"))
        if st.button(w("Send OTP")) and ident:
            if not allowed("otp:" + ident, 3):
                st.error(w("Too many attempts. Try again later."))
            else:
                code = f"{secrets.randbelow(10**6):06d}"
                try:
                    if find(ident):
                        send_otp(ident, code)
                        st.session_state.otp = {"to": ident, "hash": hashed(code),
                                                "until": time.time() + 600, "tries": 0}
                    st.info(w("If the account exists, an OTP has been sent."))
                except Exception:
                    st.error(w("OTP could not be sent. The service is not set up."))
        with st.form("reset"):
            code = st.text_input("OTP", max_chars=6)
            new = st.text_input(w("New password"), type="password")
            if st.form_submit_button(w("Reset password")):
                otp = st.session_state.get("otp")
                if otp:
                    otp["tries"] += 1
                if (otp and otp["to"] == ident and otp["tries"] <= 5 and time.time() < otp["until"]
                        and len(new) >= 8 and matches(code, otp["hash"])):
                    query("UPDATE users SET password=? WHERE id=?", (hashed(new), find(ident)["id"]))
                    del st.session_state["otp"]
                    st.success(w("Saved"))
                else:
                    st.error(w("Invalid or expired OTP, or password too short"))


def member_pages(user):
    profile, settings, privacy = st.tabs([w("Profile"), w("Settings"), w("Privacy")])
    with profile, st.form("profile"):
        photo = st.file_uploader(w("Photo"), type=["png", "jpg", "jpeg"])
        name = st.text_input(w("Name"), user["name"])
        email = clean(st.text_input(w("Gmail"), user["email"]))
        mobile = clean(st.text_input(w("Mobile number"), user["mobile"]))
        place = st.text_input(w("Place"), user["place"])
        password = st.text_input(w("Current password"), type="password")
        if st.form_submit_button(w("Save")):
            if not matches(password, user["password"]):
                st.error(w("Wrong details or password"))
            elif not valid(name, email, mobile):
                st.error(w("Enter a valid name, email, mobile and a password of 8+ characters"))
            else:
                try:
                    picture = user["photo"]
                    if photo:
                        image = Image.open(photo).convert("RGB")
                        image.thumbnail((256, 256))
                        buffer = io.BytesIO()
                        image.save(buffer, "PNG")
                        picture = buffer.getvalue()
                    query("UPDATE users SET name=?,email=?,mobile=?,place=?,photo=? WHERE id=?",
                          (name.strip(), email, mobile, place, picture, user["id"]))
                    st.rerun()
                except (sqlite3.IntegrityError, OSError) as error:
                    st.error(str(error))
    with settings:
        with st.form("password"):
            old = st.text_input(w("Current password"), type="password", key="old_pw")
            new = st.text_input(w("New password"), type="password", key="new_pw")
            if st.form_submit_button(w("Save")):
                if matches(old, user["password"]) and len(new) >= 8:
                    query("UPDATE users SET password=? WHERE id=?", (hashed(new), user["id"]))
                    st.success(w("Saved"))
                else:
                    st.error(w("Wrong details or password"))
        st.button(w("Logout"), on_click=logout)
    with privacy:
        st.write(("We store your name, Gmail, mobile number, place, photo and a hashed password. "
                  "Questions are sent to Groq to create answers. Never enter Aadhaar or bank details.",
                  "हम आपका नाम, जीमेल, मोबाइल, स्थान, फ़ोटो और हैश किया पासवर्ड रखते हैं। प्रश्न उत्तर के लिए Groq को भेजे जाते हैं। आधार या बैंक विवरण न लिखें।",
                  "మీ పేరు, జీమెయిల్, మొబైల్, ప్రాంతం, ఫోటో, హ్యాష్ చేసిన పాస్‌వర్డ్ నిల్వ చేస్తాము. ప్రశ్నలు సమాధానం కోసం Groqకు పంపబడతాయి. ఆధార్ లేదా బ్యాంక్ వివరాలు ఇవ్వవద్దు.")[lang])
        password = st.text_input(w("Current password"), type="password", key="del_pw")
        if st.button(w("Delete my account")):
            if matches(password, user["password"]):
                query("DELETE FROM users WHERE id=?", (user["id"],))
                logout()
                st.rerun()
            st.error(w("Wrong details or password"))


def render():
    user = current_user()
    member_pages(user) if user else guest_pages()