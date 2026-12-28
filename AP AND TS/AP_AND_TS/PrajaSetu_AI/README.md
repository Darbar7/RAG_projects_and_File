# PrajaSetu AI

**Connecting Citizens to Opportunities**

An independent, document-grounded information assistant for Andhra Pradesh and Telangana government schemes, scholarships, welfare benefits and citizen services.

## Included
- Chat-style interface with sidebar, suggestion chips and one search box for text, voice and file upload
- Light/Dark themes (⋮ menu → Settings) and English/Hindi/Telugu UI labels
- PDF/TXT/Markdown upload, chunking, AP/TS/Central tagging and source citations
- Keyword retrieval fallback and optional Gemini answer generation
- Voice input (needs GROQ_API_KEY for transcription) and gTTS voice output
- Guest Preview; optional email/mobile accounts with password + 6-digit OTP
- Creator credit: DARBAR N (AI Eng)

## 1. Open in VS Code
Extract the ZIP and open the `PrajaSetu_AI` folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 2. Logo and colours
The logo is `assets/prajasetu_mark.png`. Colours are in `.streamlit/config.toml` and `services/branding.py`.

## 3. Optional Gemini / voice secrets
Create `.streamlit/secrets.toml` locally (this file is ignored by Git):

```toml
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_API_KEY = "your-groq-api-key"
```

Without Gemini, the app still retrieves relevant passages and shows source excerpts. It does not fabricate a generated answer.

## 4. Configure real account + OTP delivery
The account flow requires Supabase plus an email SMTP provider and/or Twilio SMS.

### Supabase
1. Create a Supabase project.
2. Open SQL Editor and run `supabase_schema.sql`.
3. Copy the project URL and the **service_role** key from Supabase API settings.
4. Keep the service-role key server-side only, in Streamlit Secrets. Never put it in app code or GitHub.

Add to `.streamlit/secrets.toml`:

```toml
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_SERVICE_ROLE_KEY = "YOUR_SERVICE_ROLE_KEY"
```

### Email OTP (SMTP)
Add SMTP values:

```toml
SMTP_HOST = "smtp.your-provider.com"
SMTP_PORT = "587"
SMTP_USERNAME = "your-smtp-username"
SMTP_PASSWORD = "your-smtp-password"
SMTP_FROM = "verified-sender@example.com"
```

### Mobile OTP (Twilio)
Add:

```toml
TWILIO_ACCOUNT_SID = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
TWILIO_AUTH_TOKEN = "your-twilio-auth-token"
TWILIO_FROM_NUMBER = "+1xxxxxxxxxx"
```

Twilio account permissions, sender registration and destination-country rules apply. For production, add rate limiting, CAPTCHA/abuse prevention, audit logging, password reset throttling and a formal security review.

## 5. Deploy to Streamlit Community Cloud
1. Push this folder to a private or public GitHub repository.
2. Go to https://share.streamlit.io/
3. Create an app, select the repository and set main file path to `app.py`.
4. Add the same secrets in the app's **Settings → Secrets**.
5. Deploy.

## Important limitations
- Uploaded documents, chunks and query history are session-scoped; they clear when the Streamlit session restarts. Add persistent object storage and a persistent vector database for a larger production deployment.
- This starter extracts text from text-based PDFs. Scanned PDFs require OCR.
- Supabase account records persist, but add stricter rate limits, account lockout, CAPTCHA and security monitoring before public launch.
- This is not an official government portal. Verify all scheme information against official department sources.
