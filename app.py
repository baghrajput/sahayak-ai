"""
╔══════════════════════════════════════════════════════════╗
║           SAHAYAK AI — Voice Assistant for Farmers       ║
║     Multilingual · Multimodal · Offline-Ready · Free     ║
╚══════════════════════════════════════════════════════════╝

Built by: [Your Name]
GitHub  : [your-github]
LinkedIn: [your-linkedin]
"""

import os
import gradio as gr
from src.speech  import transcribe_audio, text_to_speech
from src.advisor import get_crop_advice
from src.vision  import diagnose_crop_disease
from src.utils   import SUPPORTED_LANGUAGES, get_welcome_message

# ── Language choices shown in UI ──────────────────────────
LANG_CHOICES = list(SUPPORTED_LANGUAGES.keys())


# ════════════════════════════════════════════════════════════
#  CORE PIPELINE
# ════════════════════════════════════════════════════════════

def voice_pipeline(audio_path, language):
    """
    Full voice pipeline:
      Audio → Whisper STT → LLM Crop Advisor → TTS → Audio response
    """
    if audio_path is None:
        return None, "❌ Please record or upload audio first.", ""

    lang_code = SUPPORTED_LANGUAGES[language]

    # Step 1 — Speech to Text
    question_text = transcribe_audio(audio_path, lang_code)
    if not question_text:
        return None, "❌ Could not understand audio. Please speak clearly.", ""

    # Step 2 — Get AI crop advice
    answer_text = get_crop_advice(question_text, language, lang_code)

    # Step 3 — Text to Speech
    audio_response = text_to_speech(answer_text, lang_code)

    return audio_response, answer_text, f"📝 You asked: {question_text}"


def text_pipeline(question_text, language):
    """
    Text-only pipeline for typed questions
    """
    if not question_text.strip():
        return None, "❌ Please type a question.", ""

    lang_code = SUPPORTED_LANGUAGES[language]
    answer_text = get_crop_advice(question_text, language, lang_code)
    audio_response = text_to_speech(answer_text, lang_code)

    return audio_response, answer_text, f"📝 Question: {question_text}"


def image_pipeline(image, language, extra_context):
    """
    Crop disease pipeline:
      Image → YOLOv8/ResNet → Disease name + cure in farmer's language
    """
    if image is None:
        return None, "❌ Please upload a crop photo.", ""

    lang_code = SUPPORTED_LANGUAGES[language]
    result_text = diagnose_crop_disease(image, language, lang_code, extra_context)
    audio_response = text_to_speech(result_text, lang_code)

    return audio_response, result_text, "🔬 Disease analysis complete"


# ════════════════════════════════════════════════════════════
#  GRADIO UI
# ════════════════════════════════════════════════════════════

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@400;600;800&family=Noto+Nastaliq+Urdu&display=swap');

:root {
    --earth:   #2d4a1e;
    --leaf:    #4a7c2f;
    --sun:     #e8a020;
    --sky:     #87ceeb;
    --cream:   #fdf6e3;
    --text:    #1a2e0a;
    --muted:   #6b7c5a;
    --card:    #ffffff;
    --shadow:  0 4px 24px rgba(45,74,30,0.12);
}

body { font-family: 'Baloo 2', cursive !important; background: var(--cream) !important; }

.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }

.main-header {
    background: linear-gradient(135deg, #2d4a1e 0%, #4a7c2f 50%, #6aaa3f 100%);
    border-radius: 24px;
    padding: 36px 40px;
    margin-bottom: 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow);
}

.main-header::before {
    content: '🌾🌱🌿🍃🌾🌱🌿🍃🌾🌱🌿🍃';
    position: absolute;
    top: 8px; left: 0; right: 0;
    font-size: 20px;
    letter-spacing: 8px;
    opacity: 0.3;
}

.main-title {
    font-size: 3rem !important;
    font-weight: 800 !important;
    color: white !important;
    margin: 0 !important;
    text-shadow: 0 2px 12px rgba(0,0,0,0.3);
    letter-spacing: -1px;
}

.main-subtitle {
    color: rgba(255,255,255,0.85) !important;
    font-size: 1.1rem !important;
    margin-top: 8px !important;
}

.stat-row {
    display: flex;
    justify-content: center;
    gap: 24px;
    margin-top: 20px;
    flex-wrap: wrap;
}

.stat-pill {
    background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.3);
    color: white;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
}

.tab-nav button {
    font-family: 'Baloo 2', cursive !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}

.result-box {
    background: linear-gradient(135deg, #f0f7e8, #e8f5d0) !important;
    border: 2px solid #4a7c2f !important;
    border-radius: 16px !important;
    font-size: 15px !important;
    line-height: 1.8 !important;
}

.language-selector { font-weight: 600 !important; }

footer { display: none !important; }
"""

# ── Build the UI ─────────────────────────────────────────
with gr.Blocks(css=CSS, title="🌾 Sahayak AI — Farmer's Voice Assistant") as demo:

    # ── HEADER ────────────────────────────────────────────
    gr.HTML("""
    <div class="main-header">
      <h1 class="main-title">🌾 Sahayak AI</h1>
      <p class="main-subtitle">
        सहायक AI · ਸਹਾਇਕ AI · সহায়ক AI · مددگار AI<br>
        <strong>Voice-Powered Agricultural Assistant for 500 Million Farmers</strong>
      </p>
      <div class="stat-row">
        <span class="stat-pill">🗣️ 6 Languages</span>
        <span class="stat-pill">🌿 Crop Disease Detection</span>
        <span class="stat-pill">💸 100% Free & Open Source</span>
        <span class="stat-pill">📵 Offline Capable</span>
      </div>
    </div>
    """)

    # ── LANGUAGE SELECTOR ─────────────────────────────────
    with gr.Row():
        language_dd = gr.Dropdown(
            choices=LANG_CHOICES,
            value="Urdu (اردو)",
            label="🌐 Select Your Language / اپنی زبان منتخب کریں",
            elem_classes=["language-selector"],
            scale=2
        )
        gr.HTML("""
        <div style="background:#fff8e1;border:2px solid #e8a020;border-radius:12px;
                    padding:14px 18px;font-size:13px;line-height:1.7;flex:1">
          <strong>🎯 How to use / استعمال کا طریقہ:</strong><br>
          1️⃣ Select your language above<br>
          2️⃣ Ask by voice, text, or send a crop photo<br>
          3️⃣ Get instant advice in your own language 🌾
        </div>
        """)

    # ── TABS ──────────────────────────────────────────────
    with gr.Tabs(elem_classes=["tab-nav"]):

        # ── TAB 1: VOICE ──────────────────────────────────
        with gr.TabItem("🎤 Voice Question / آواز سے سوال"):
            gr.Markdown("### 🎙️ Speak your farming question — get an answer in your language")
            with gr.Row():
                with gr.Column(scale=1):
                    audio_in = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="🎤 Record or Upload Your Question"
                    )
                    voice_btn = gr.Button(
                        "🌾 Get Farming Advice",
                        variant="primary",
                        size="lg"
                    )
                with gr.Column(scale=1):
                    voice_question_lbl = gr.Markdown("")
                    voice_answer_txt   = gr.Textbox(
                        label="📋 AI Answer (Text)",
                        lines=6,
                        elem_classes=["result-box"]
                    )
                    voice_audio_out = gr.Audio(
                        label="🔊 Listen to Answer",
                        type="filepath",
                        autoplay=True
                    )

            voice_btn.click(
                fn=voice_pipeline,
                inputs=[audio_in, language_dd],
                outputs=[voice_audio_out, voice_answer_txt, voice_question_lbl]
            )

            # Example questions
            gr.Examples(
                examples=[
                    ["میری گندم کی فصل پیلی ہو رہی ہے کیا کروں؟"],
                    ["मेरी फसल में कीड़े लग गए हैं क्या करूं?"],
                    ["আমার ধানের পাতা হলুদ হয়ে যাচ্ছে কী করব?"],
                    ["My tomato plants have black spots, what should I do?"],
                ],
                inputs=[gr.Textbox(visible=False)],
                label="💡 Example Questions"
            )

        # ── TAB 2: TEXT ───────────────────────────────────
        with gr.TabItem("⌨️ Type Question / لکھ کر سوال"):
            gr.Markdown("### ✍️ Type your farming question in any language")
            with gr.Row():
                with gr.Column(scale=1):
                    text_in = gr.Textbox(
                        placeholder="میری فصل کے بارے میں سوال پوچھیں... / अपना सवाल लिखें... / Type your question...",
                        label="❓ Your Question",
                        lines=4
                    )
                    text_btn = gr.Button("🌿 Get Advice", variant="primary", size="lg")

                with gr.Column(scale=1):
                    text_question_lbl = gr.Markdown("")
                    text_answer_txt = gr.Textbox(
                        label="📋 AI Answer",
                        lines=6,
                        elem_classes=["result-box"]
                    )
                    text_audio_out = gr.Audio(
                        label="🔊 Listen to Answer",
                        type="filepath",
                        autoplay=True
                    )

            text_btn.click(
                fn=text_pipeline,
                inputs=[text_in, language_dd],
                outputs=[text_audio_out, text_answer_txt, text_question_lbl]
            )

        # ── TAB 3: CROP DISEASE VISION ────────────────────
        with gr.TabItem("📸 Crop Disease / فصل کی بیماری"):
            gr.Markdown("### 🔬 Upload a photo of your sick crop — AI will diagnose it")
            with gr.Row():
                with gr.Column(scale=1):
                    crop_img = gr.Image(
                        label="📸 Upload Crop Photo",
                        type="pil",
                        height=280
                    )
                    crop_context = gr.Textbox(
                        placeholder="Optional: wheat crop, 3 weeks old, Punjab region...",
                        label="🌾 Extra context (optional)",
                        lines=2
                    )
                    img_btn = gr.Button("🔍 Diagnose Disease", variant="primary", size="lg")

                with gr.Column(scale=1):
                    img_status_lbl  = gr.Markdown("")
                    img_answer_txt  = gr.Textbox(
                        label="🩺 Diagnosis & Treatment",
                        lines=8,
                        elem_classes=["result-box"]
                    )
                    img_audio_out = gr.Audio(
                        label="🔊 Listen to Diagnosis",
                        type="filepath",
                        autoplay=True
                    )

            img_btn.click(
                fn=image_pipeline,
                inputs=[crop_img, language_dd, crop_context],
                outputs=[img_audio_out, img_answer_txt, img_status_lbl]
            )

        # ── TAB 4: ABOUT ──────────────────────────────────
        with gr.TabItem("ℹ️ About / تعارف"):
            gr.Markdown("""
## 🌾 About Sahayak AI

**Sahayak** (सहायक / سہایک) means *"Helper"* in Urdu, Hindi, and Punjabi.

### 🎯 The Problem We Solve
500 million smallholder farmers across South Asia and Africa lack access to modern agricultural knowledge because:
- It exists only in English
- It requires internet connectivity
- It assumes literacy

**Sahayak AI breaks all three barriers.**

### 🧠 Technology Stack
| Component | Technology |
|-----------|-----------|
| Speech Recognition | OpenAI Whisper Large v3 |
| Language Model | LLaMA 3 / Mistral (fine-tuned on AgriData) |
| Crop Disease Vision | YOLOv8 + Plant Village dataset |
| Text to Speech | Coqui TTS (multilingual) |
| Interface | Gradio |
| Deployment | HuggingFace Spaces (Free) |

### 🌍 Supported Languages
🇵🇰 Urdu · 🇮🇳 Hindi · 🇮🇳 Punjabi · 🇧🇩 Bengali · 🌍 Swahili · 🌐 English

### 📊 Impact Potential
- 500M+ farmers who could benefit
- 78% of Pakistan's rural population speaks Urdu/Punjabi
- Crop disease causes **$220 billion** in annual losses globally

### 👨‍💻 Built By
An AI Engineer with an RTX 4070, a weekend, and a belief that AI should serve everyone — not just English speakers.

---
*⭐ Star this on GitHub · 🔗 Connect on LinkedIn · 🤗 Try on HuggingFace*
            """)

    # ── FOOTER ────────────────────────────────────────────
    gr.HTML("""
    <div style="text-align:center;margin-top:32px;padding:20px;
                background:linear-gradient(135deg,#2d4a1e,#4a7c2f);
                border-radius:16px;color:white;">
      <strong style="font-size:18px;">🌾 Sahayak AI</strong> &nbsp;·&nbsp;
      Built with ❤️ for farmers who feed the world &nbsp;·&nbsp;
      <span style="opacity:0.8">Powered by RTX 4070 + PyTorch + Whisper + LLaMA</span>
      <br><br>
      <span style="opacity:0.7;font-size:12px;">
        Open Source · Free Forever · No Login Required
      </span>
    </div>
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True
    )
