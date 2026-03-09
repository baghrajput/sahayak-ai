"""
speech.py — Whisper Speech-to-Text + Multilingual Text-to-Speech
Uses OpenAI Whisper (runs 100% locally on RTX 4070)
"""

import os
import torch
import tempfile
import warnings
warnings.filterwarnings("ignore")

# ── Lazy imports (loaded once on first call) ──────────────
_whisper_model = None
_tts_engine    = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _load_whisper():
    """Load Whisper model once and cache it."""
    global _whisper_model
    if _whisper_model is None:
        try:
            import whisper
            print(f"🎤 Loading Whisper large-v3 on {DEVICE}...")
            _whisper_model = whisper.load_model("large-v3", device=DEVICE)
            print("✅ Whisper ready!")
        except ImportError:
            print("⚠️  openai-whisper not installed. Using faster-whisper fallback.")
            from faster_whisper import WhisperModel
            _whisper_model = WhisperModel(
                "large-v3",
                device=DEVICE,
                compute_type="float16" if DEVICE == "cuda" else "int8"
            )
    return _whisper_model


def transcribe_audio(audio_path: str, lang_code: str) -> str:
    """
    Convert farmer's voice to text using Whisper.
    Supports Urdu, Hindi, Punjabi, Bengali, Swahili, English.
    """
    if not audio_path or not os.path.exists(audio_path):
        return ""

    try:
        model = _load_whisper()

        # Map our lang codes to Whisper language codes
        whisper_lang_map = {
            "ur": "ur",   # Urdu
            "hi": "hi",   # Hindi
            "pa": "pa",   # Punjabi
            "bn": "bn",   # Bengali
            "sw": "sw",   # Swahili
            "en": "en",   # English
        }
        wlang = whisper_lang_map.get(lang_code, None)

        # Transcribe
        if hasattr(model, 'transcribe'):
            # Standard whisper
            result = model.transcribe(
                audio_path,
                language=wlang,
                task="transcribe",
                fp16=(DEVICE == "cuda")
            )
            return result["text"].strip()
        else:
            # faster-whisper
            segments, _ = model.transcribe(
                audio_path,
                language=wlang,
                task="transcribe"
            )
            return " ".join([s.text for s in segments]).strip()

    except Exception as e:
        print(f"❌ Transcription error: {e}")
        return ""


def text_to_speech(text: str, lang_code: str) -> str | None:
    """
    Convert AI answer to audio in farmer's language.
    Uses gTTS (online) with fallback to pyttsx3 (offline).
    Returns path to audio file.
    """
    if not text:
        return None

    # gTTS language map
    gtts_lang_map = {
        "ur": "ur",
        "hi": "hi",
        "pa": "pa",   # Punjabi (gTTS uses hi as fallback)
        "bn": "bn",
        "sw": "sw",
        "en": "en",
    }

    tmp_path = tempfile.mktemp(suffix=".mp3")

    # ── Try gTTS first (online) ────────────────────────────
    try:
        from gtts import gTTS
        lang = gtts_lang_map.get(lang_code, "en")
        # gTTS doesn't support Punjabi directly — use Hindi
        if lang == "pa":
            lang = "hi"
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(tmp_path)
        return tmp_path
    except Exception as e:
        print(f"⚠️  gTTS failed ({e}), trying offline fallback...")

    # ── Offline fallback: pyttsx3 ─────────────────────────
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.save_to_file(text, tmp_path.replace(".mp3", ".wav"))
        engine.runAndWait()
        return tmp_path.replace(".mp3", ".wav")
    except Exception as e:
        print(f"❌ TTS completely failed: {e}")
        return None
