"""AP scheme list from the 51-entry master register (25 Dec 2026), grouped by topic."""
import re

AP_SCHEMES = {
    "Farmers and livelihoods": [
        "Annadata Sukhibhava (earlier YSR Rythu Bharosa)", "YSR Input Subsidy", "Crop insurance (PMFBY / RWBCIS)",
        "YSR Jala Kala", "NTR Jala Siri", "Livestock loss compensation", "Agrarian suicide ex-gratia", "Matsyakara Sevalo"],
    "Education and students": [
        "Post Matric Scholarship: tuition and maintenance (earlier Vidya Deevena and Vasathi Deevena)",
        "Ambedkar Overseas Vidya Nidhi", "Thalliki Vandanam (earlier Amma Vodi)",
        "Sarvepalli Radhakrishnan Vidya Mitra (earlier Vidya Kanuka)", "Civil Services Examination incentives", "MEGA DSC Free Coaching"],
    "Health, insurance and pensions": [
        "Dr. NTR Vaidya Seva (earlier Aarogyasri)", "AP Sanjeevani", "NTR Bharosa Pension", "NTR Baby Kit",
        "YSR Bima / Chandranna Bima"],
    "Women, marriage and families": [
        "Stree Shakti (free bus travel)", "Deepam 2.0", "Aadabidda Nidhi (proposed)", "Chandranna Pelli Kanuka",
        "YSR Shaadi Tohfa", "YSR Cheyutha", "YSR Kapu Nestham", "YSR EBC Nestham", "Pillale Sampada"],
    "Jobs, trades and business": [
        "Nirudyoga Bruthi / Unemployment Allowance", "Auto Driver Sevalo (earlier Vahana Mitra)",
        "Nethanna Sevalo (earlier Nethanna Nestham)", "Jagananna Chedodu", "Jagananna Thodu", "YSR Law Nestham",
        "Chief Minister's Entrepreneur Programme", "Urjaveer"],
    "Housing, power and other support": [
        "Pedalandariki Illu (house sites)", "Free Electricity for Weavers", "Divyang Shakti (disability travel)",
        "Garuda (funeral expenses, Brahmin Welfare Corporation)"],
}

FILLER = {"ap", "andhra", "pradesh", "about", "all", "list", "show", "me", "the", "of", "government", "govt",
          "what", "are", "in", "give", "tell", "state", "welfare"}


def list_answer(question, states):
    """Full AP list for requests like 'ap schemes'; None for anything more specific."""
    words = re.findall(r"[a-z]+", question.lower())
    asks = [w for w in words if re.fullmatch(r"s(c|ec|hc)[a-z]{0,3}m[a-z]?s", w)]
    if not asks or "AP" not in states or any(w not in FILLER and w not in asks for w in words):
        return None
    text = "Here are the Andhra Pradesh schemes I know about:\n"
    for group, names in AP_SCHEMES.items():
        text += f"\n**{group}**\n" + "".join(f"- {n}\n" for n in names)
    return text + ("\nSome of these are older or proposed, and their current status may differ. "
                   "Type a scheme name to ask about eligibility, benefits or how to apply.")