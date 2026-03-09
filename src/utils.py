"""
utils.py — Language configs and helper utilities
"""

# ── Supported languages ────────────────────────────────────
# Display name → ISO 639-1 code
SUPPORTED_LANGUAGES = {
    "Urdu (اردو)":       "ur",
    "Hindi (हिंदी)":      "hi",
    "Punjabi (ਪੰਜਾਬੀ)":   "pa",
    "Bengali (বাংলা)":    "bn",
    "Swahili (Kiswahili)":"sw",
    "English":            "en",
}

# ── Welcome messages per language ─────────────────────────
WELCOME_MESSAGES = {
    "ur": "سلام! میں سہایک AI ہوں۔ اپنی فصل کے بارے میں کوئی بھی سوال پوچھیں۔",
    "hi": "नमस्ते! मैं सहायक AI हूं। अपनी फसल के बारे में कोई भी सवाल पूछें।",
    "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਮੈਂ ਸਹਾਇਕ AI ਹਾਂ। ਆਪਣੀ ਫ਼ਸਲ ਬਾਰੇ ਕੋਈ ਵੀ ਸਵਾਲ ਪੁੱਛੋ।",
    "bn": "নমস্কার! আমি সহায়ক AI। আপনার ফসল সম্পর্কে যেকোনো প্রশ্ন জিজ্ঞেস করুন।",
    "sw": "Habari! Mimi ni Sahayak AI. Uliza swali lolote kuhusu mazao yako.",
    "en": "Hello! I'm Sahayak AI. Ask me anything about your crops.",
}


def get_welcome_message(lang_code: str) -> str:
    return WELCOME_MESSAGES.get(lang_code, WELCOME_MESSAGES["en"])


def format_response_for_speech(text: str) -> str:
    """Strip markdown formatting for clean TTS output."""
    import re
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # bold
    text = re.sub(r'\*(.+?)\*',     r'\1', text)  # italic
    text = re.sub(r'#+\s',          '',    text)  # headers
    text = re.sub(r'[-–—]\s',       '',    text)  # bullets
    text = re.sub(r'🌾|💊|🛡️|📊|🔬|✅|⚠️|❌', '', text)  # emojis
    return text.strip()


def detect_language_from_text(text: str) -> str:
    """
    Simple heuristic language detection from script.
    For production, use langdetect library.
    """
    urdu_chars    = set('ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوہیے')
    hindi_chars   = set('अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह')
    bengali_chars = set('অআইউএওকখগঘচছজঝটঠডঢতথদধনপফবভমযরলশষসহ')

    text_set = set(text)
    if text_set & urdu_chars:
        return "ur"
    elif text_set & hindi_chars:
        return "hi"
    elif text_set & bengali_chars:
        return "bn"
    else:
        return "en"
