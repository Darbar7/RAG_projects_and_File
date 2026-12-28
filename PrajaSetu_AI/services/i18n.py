"""Interface text for English, Hindi and Telugu."""

LANG = {
    "English": {
        "home": "Home", "workspace": "Knowledge workspace", "account": "My account",
        "about": "About", "ask": "What service or scheme are you looking for?",
        "answer": "Search PrajaSetu", "upload": "Add government documents",
        "language": "Language", "theme": "Appearance", "precautions": "Important information",
        "question_placeholder": "Try: What scholarships are available for degree students in Andhra Pradesh?",
        "no_docs": "The knowledge library is empty. Add official AP or Telangana documents in the Knowledge Workspace to enable cited answers.",
        "sources": "Sources and document references", "read": "Read answer aloud",
        "guest": "Continue as guest", "history": "My recent questions", "name": "Full name",
        "email": "Email address", "phone": "Mobile number", "password": "Password",
        "login": "Sign in", "signup": "Create account", "logout": "Sign out",
        "send_otp": "Continue", "verify_otp": "Verify OTP", "otp": "6-digit OTP",
        "search": "Search", "welcome": "Empowering citizens with public services",
        "welcome_sub": "Discover government schemes, scholarships, welfare benefits and essential citizen services across Andhra Pradesh and Telangana.",
    },
    "हिन्दी": {
        "home": "होम", "workspace": "ज्ञान केंद्र", "account": "मेरा खाता",
        "about": "परिचय", "ask": "आप कौन-सी योजना या सेवा खोज रहे हैं?",
        "answer": "प्रजासेतु में खोजें", "upload": "सरकारी दस्तावेज़ जोड़ें",
        "language": "भाषा", "theme": "रूप", "precautions": "महत्वपूर्ण जानकारी",
        "question_placeholder": "उदाहरण: आंध्र प्रदेश में डिग्री छात्रों के लिए कौन-सी छात्रवृत्तियाँ हैं?",
        "no_docs": "ज्ञान केंद्र खाली है। प्रमाणित उत्तरों के लिए AP या तेलंगाना के आधिकारिक दस्तावेज़ जोड़ें।",
        "sources": "स्रोत और दस्तावेज़ संदर्भ", "read": "उत्तर सुनें",
        "guest": "अतिथि के रूप में जारी रखें", "history": "मेरे हाल के प्रश्न",
        "name": "पूरा नाम", "email": "ईमेल पता", "phone": "मोबाइल नंबर",
        "password": "पासवर्ड", "login": "साइन इन", "signup": "खाता बनाएँ",
        "logout": "साइन आउट", "send_otp": "जारी रखें", "verify_otp": "OTP सत्यापित करें",
        "otp": "6 अंकों का OTP", "search": "खोजें",
        "welcome": "नागरिकों के लिए सार्वजनिक सेवाओं का एक मंच",
        "welcome_sub": "आंध्र प्रदेश और तेलंगाना की सरकारी योजनाएँ, छात्रवृत्तियाँ, कल्याण लाभ और नागरिक सेवाएँ खोजें।",
    },
    "తెలుగు": {
        "home": "హోమ్", "workspace": "నాలెడ్జ్ కేంద్రం", "account": "నా ఖాతా",
        "about": "మా గురించి", "ask": "మీరు ఏ పథకం లేదా సేవ కోసం వెతుకుతున్నారు?",
        "answer": "ప్రజాసేతులో వెతకండి", "upload": "ప్రభుత్వ పత్రాలను జోడించండి",
        "language": "భాష", "theme": "రూపం", "precautions": "ముఖ్యమైన సమాచారం",
        "question_placeholder": "ఉదాహరణ: ఆంధ్రప్రదేశ్‌లో డిగ్రీ విద్యార్థులకు ఏ స్కాలర్‌షిప్‌లు ఉన్నాయి?",
        "no_docs": "నాలెడ్జ్ కేంద్రం ఖాళీగా ఉంది. ఆధారాలతో సమాధానాల కోసం AP లేదా తెలంగాణ అధికారిక పత్రాలను జోడించండి.",
        "sources": "మూలాలు మరియు పత్రాల సూచనలు", "read": "సమాధానాన్ని వినండి",
        "guest": "అతిథిగా కొనసాగండి", "history": "నా ఇటీవలి ప్రశ్నలు",
        "name": "పూర్తి పేరు", "email": "ఈమెయిల్ చిరునామా", "phone": "మొబైల్ నంబర్",
        "password": "పాస్‌వర్డ్", "login": "సైన్ ఇన్", "signup": "ఖాతా సృష్టించండి",
        "logout": "సైన్ అవుట్", "send_otp": "కొనసాగించండి", "verify_otp": "OTP ధృవీకరించండి",
        "otp": "6 అంకెల OTP", "search": "వెతకండి",
        "welcome": "ప్రజా సేవలను పౌరులకు మరింత చేరువగా",
        "welcome_sub": "ఆంధ్రప్రదేశ్ మరియు తెలంగాణ ప్రభుత్వ పథకాలు, స్కాలర్‌షిప్‌లు, సంక్షేమ ప్రయోజనాలు, పౌర సేవలను తెలుసుకోండి.",
    },
}

# Strings added for the chat-style interface.
EXTRA = {
    "English": {"greet": "How can I help you today?", "new": "New chat", "ask_short": "Ask about a scheme, scholarship or service…",
                "recent": "This chat", "thinking": "Searching your documents…",
                "chips": ["🎓 Scholarships", "🌾 Farmer schemes", "👩 Women & children", "🧓 Pensions", "🪪 Certificates", "💼 Business & MSME"]},
    "हिन्दी": {"greet": "आज मैं आपकी क्या मदद करूँ?", "new": "नई चैट", "ask_short": "किसी योजना, छात्रवृत्ति या सेवा के बारे में पूछें…",
                "recent": "यह चैट", "thinking": "आपके दस्तावेज़ों में खोज रहे हैं…",
                "chips": ["🎓 छात्रवृत्ति", "🌾 किसान योजनाएँ", "👩 महिला और बाल", "🧓 पेंशन", "🪪 प्रमाणपत्र", "💼 व्यापार और MSME"]},
    "తెలుగు": {"greet": "ఈరోజు నేను మీకు ఎలా సహాయం చేయగలను?", "new": "కొత్త చాట్", "ask_short": "పథకం, స్కాలర్‌షిప్ లేదా సేవ గురించి అడగండి…",
                "recent": "ఈ చాట్", "thinking": "మీ పత్రాల్లో వెతుకుతున్నాం…",
                "chips": ["🎓 స్కాలర్‌షిప్‌లు", "🌾 రైతు పథకాలు", "👩 మహిళా శిశు", "🧓 పెన్షన్లు", "🪪 ధృవపత్రాలు", "💼 వ్యాపారం & MSME"]},
}
for _name, _strings in EXTRA.items():
    LANG[_name].update(_strings)

GREETINGS = {
    "hi", "hii", "hiii", "hello", "helo", "hey", "hai", "namaste", "namaskaram", "vanakkam",
    "good morning", "good afternoon", "good evening", "hi there", "hello there",
    "नमस्ते", "नमस्कार", "हाय", "हेलो", "నమస్తే", "నమస్కారం", "హాయ్", "హలో",
}
THANKS = {"thanks", "thank you", "thankyou", "धन्यवाद", "ధన్యవాదాలు"}

REPLIES = {
    "English": {
        "greet": "Hello! 👋 I'm PrajaSetu AI. I can help you find Andhra Pradesh and Telangana schemes, scholarships and citizen services.\n\nAttach a scheme document with **+**, then ask me something like:\n- Who is eligible for this scholarship?\n- Which documents do I need?\n- How do I apply?",
        "thanks": "You're welcome! Ask me anything else about a scheme or service.",
    },
    "हिन्दी": {
        "greet": "नमस्ते! 👋 मैं प्रजासेतु AI हूँ। मैं आंध्र प्रदेश और तेलंगाना की योजनाएँ, छात्रवृत्तियाँ और नागरिक सेवाएँ खोजने में मदद करता हूँ।\n\n**+** से कोई योजना दस्तावेज़ जोड़ें, फिर पूछें:\n- इस छात्रवृत्ति के लिए कौन पात्र है?\n- कौन-से दस्तावेज़ चाहिए?\n- आवेदन कैसे करें?",
        "thanks": "आपका स्वागत है! किसी और योजना या सेवा के बारे में पूछें।",
    },
    "తెలుగు": {
        "greet": "నమస్కారం! 👋 నేను ప్రజాసేతు AI. ఆంధ్రప్రదేశ్, తెలంగాణ పథకాలు, స్కాలర్‌షిప్‌లు, పౌర సేవలను తెలుసుకోవడానికి సహాయం చేస్తాను.\n\n**+** తో ఒక పథకం పత్రాన్ని జోడించి, ఇలా అడగండి:\n- ఈ స్కాలర్‌షిప్‌కు ఎవరు అర్హులు?\n- ఏ పత్రాలు కావాలి?\n- ఎలా దరఖాస్తు చేయాలి?",
        "thanks": "మీకు స్వాగతం! మరే పథకం లేదా సేవ గురించి అయినా అడగండి.",
    },
}

# Search queries behind the six suggestion chips (same order as "chips").
CHIP_QUERIES = [
    "Student scholarships: eligibility, documents and how to apply",
    "Farmer welfare schemes: eligibility, benefits and how to apply",
    "Women and child welfare schemes: eligibility and how to apply",
    "Pensions and social security: eligibility, documents and how to apply",
    "Income, residence, caste, birth and death certificates: how to apply",
    "Business registration, trade licence and MSME support",
]
