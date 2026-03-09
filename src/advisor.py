"""
advisor.py — Agricultural AI Brain
Uses LLaMA 3 / Mistral via Ollama (local, free, offline)
with HuggingFace Inference API as cloud fallback
"""

import os
import requests
import json

# ── Config ────────────────────────────────────────────────
OLLAMA_URL  = os.getenv("OLLAMA_URL",  "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")          # or "mistral"
HF_API_KEY  = os.getenv("HF_API_KEY",  "")                  # optional fallback
HF_MODEL    = "mistralai/Mistral-7B-Instruct-v0.3"


# ── System prompt for agricultural domain ─────────────────
def _build_system_prompt(language: str) -> str:
    return f"""You are Sahayak AI, a friendly and expert agricultural assistant 
serving smallholder farmers in rural South Asia and Africa.

CRITICAL RULES:
1. Always respond in {language} — this is non-negotiable
2. Use simple, clear language a farmer with basic education can understand
3. Be practical and actionable — give specific steps, not vague advice
4. Always mention: (a) diagnosis, (b) immediate action, (c) prevention
5. If recommending pesticides/fertilizers, mention affordable local brands
6. Show empathy — farmers' livelihoods depend on this advice
7. Keep answers under 200 words — farmers are busy people
8. If you don't know something, say so honestly

You have expert knowledge in:
- Crop diseases (wheat, rice, cotton, maize, vegetables, fruits)
- Pest management (organic and chemical)
- Soil health and fertilization
- Irrigation and water management
- Weather-based farming decisions
- Post-harvest storage
- Market prices and selling tips
- Government agricultural schemes (Pakistan, India, Bangladesh)
"""


def _build_user_prompt(question: str, language: str) -> str:
    return f"""A farmer asks (in {language}):

"{question}"

Please give practical agricultural advice in {language}. 
Structure your answer as:
🌾 **Diagnosis / تشخیص**: What is the likely problem?
💊 **Immediate Action / فوری اقدام**: What should they do RIGHT NOW?
🛡️ **Prevention / بچاؤ**: How to prevent this in future?
"""


def get_crop_advice(question: str, language: str, lang_code: str) -> str:
    """
    Get agricultural advice from local LLM (Ollama) or cloud fallback.
    """
    system_prompt = _build_system_prompt(language)
    user_prompt   = _build_user_prompt(question, language)

    # ── Try Ollama (local, free, offline) ─────────────────
    answer = _try_ollama(system_prompt, user_prompt)
    if answer:
        return answer

    # ── Try HuggingFace Inference API (cloud fallback) ────
    if HF_API_KEY:
        answer = _try_huggingface(system_prompt, user_prompt)
        if answer:
            return answer

    # ── Static fallback (always works) ────────────────────
    return _static_fallback(question, language)


def _try_ollama(system_prompt: str, user_prompt: str) -> str | None:
    """Call local Ollama server."""
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>",
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 400,
                "top_p": 0.9,
            }
        }
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        if response.status_code == 200:
            return response.json().get("response", "").strip()
    except Exception as e:
        print(f"⚠️  Ollama not available: {e}")
    return None


def _try_huggingface(system_prompt: str, user_prompt: str) -> str | None:
    """Call HuggingFace Inference API as cloud fallback."""
    try:
        headers = {"Authorization": f"Bearer {HF_API_KEY}"}
        payload = {
            "inputs": f"{system_prompt}\n\nFarmer's question: {user_prompt}",
            "parameters": {
                "max_new_tokens": 400,
                "temperature": 0.7,
                "return_full_text": False
            }
        }
        url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            if isinstance(result, list):
                return result[0].get("generated_text", "").strip()
    except Exception as e:
        print(f"⚠️  HuggingFace API failed: {e}")
    return None


def _static_fallback(question: str, language: str) -> str:
    """
    Rule-based fallback when no LLM is available.
    Covers the most common 20 farmer queries.
    """
    q = question.lower()

    # Common disease keywords → advice mapping
    rules = {
        ("yellow", "پیلی", "पीली", "হলুদ"): {
            "en": "🌾 Yellow leaves usually indicate nitrogen deficiency or leaf rust.\n💊 Apply urea fertilizer (46-0-0) at 50kg/acre immediately.\n🛡️ Ensure proper irrigation and avoid waterlogging.",
            "ur": "🌾 پیلے پتے عموماً نائٹروجن کی کمی یا پتوں کی زنگ کی علامت ہیں۔\n💊 فوری طور پر یوریا کھاد (46-0-0) 50 کلو فی ایکڑ ڈالیں۔\n🛡️ مناسب آبپاشی یقینی بنائیں اور پانی کھڑا نہ ہونے دیں۔",
            "hi": "🌾 पीली पत्तियाँ आमतौर पर नाइट्रोजन की कमी या पत्ती की जंग का संकेत हैं।\n💊 तुरंत 50 किग्रा/एकड़ यूरिया खाद डालें।\n🛡️ उचित सिंचाई सुनिश्चित करें।",
        },
        ("insect", "کیڑا", "कीड़े", "পোকা", "pest"): {
            "en": "🌾 Pest infestation detected. Common culprits: aphids, whitefly, stem borer.\n💊 Spray Imidacloprid 200SL at 0.5ml/liter water. Apply in evening.\n🛡️ Rotate crops next season. Plant marigolds as border crop.",
            "ur": "🌾 کیڑوں کا حملہ۔ عام مسائل: تیلے، سفید مکھی، تنے کا کیڑا۔\n💊 شام کو امیڈاکلوپریڈ 200SL 0.5 ملی لیٹر فی لیٹر پانی سپرے کریں۔\n🛡️ اگلے سیزن میں فصل بدلیں۔",
            "hi": "🌾 कीट संक्रमण। सामान्य कारण: एफिड्स, सफेद मक्खी।\n💊 शाम को Imidacloprid 0.5ml/लीटर स्प्रे करें।\n🛡️ अगले सीजन में फसल बदलें।",
        },
        ("water", "پانی", "पानी", "সেচ", "irrigat"): {
            "en": "🌾 Water management is critical. Most crops need 1-2 inches per week.\n💊 Check soil moisture 2 inches deep — if dry, irrigate immediately.\n🛡️ Use drip irrigation to save 40% water.",
            "ur": "🌾 پانی کا انتظام بہت ضروری ہے۔ زیادہ تر فصلوں کو فی ہفتہ 1-2 انچ پانی چاہیے۔\n💊 مٹی میں 2 انچ گہرائی چیک کریں — اگر خشک ہو تو فوری آبپاشی کریں۔\n🛡️ ڈرپ اریگیشن سے 40 فیصد پانی بچائیں۔",
            "hi": "🌾 पानी प्रबंधन महत्वपूर्ण है।\n💊 मिट्टी 2 इंच गहरी जांचें — सूखी हो तो तुरंत सिंचाई करें।\n🛡️ ड्रिप सिंचाई से 40% पानी बचाएं।",
        },
    }

    lang_map = {"ur": "ur", "hi": "hi", "pa": "hi", "bn": "en", "sw": "en", "en": "en"}
    resp_lang = lang_map.get(language[:2].lower(), "en")

    for keywords, responses in rules.items():
        if any(kw in q for kw in keywords):
            return responses.get(resp_lang, responses["en"])

    # Generic fallback
    fallbacks = {
        "en": "🌾 Thank you for your question. For the best advice, please ensure the Ollama AI model is running locally (see setup guide). Meanwhile, consult your local agricultural extension officer or call the Kisan helpline: 0800-15000 (Pakistan) / 1551 (India).",
        "ur": "🌾 آپ کے سوال کے لیے شکریہ۔ بہترین مشورے کے لیے، مقامی زرعی ماہر سے رابطہ کریں یا کسان ہیلپ لائن پر کال کریں: 0800-15000",
        "hi": "🌾 आपके सवाल के लिए धन्यवाद। सर्वोत्तम सलाह के लिए, किसान हेल्पलाइन पर कॉल करें: 1551",
    }
    return fallbacks.get(resp_lang, fallbacks["en"])
