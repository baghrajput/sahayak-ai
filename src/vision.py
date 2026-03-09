"""
vision.py — Crop Disease Detection from Images
Uses ResNet-50 fine-tuned on PlantVillage dataset
38 disease classes across 14 crop types
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms, models

# ── Config ────────────────────────────────────────────────
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/crop_disease_model.pth")


NUM_CLASSES = 15

# PlantVillage 38-class labels
DISEASE_CLASSES = [
    "Pepper__bell___Bacterial_spot", "Pepper__bell___healthy",
    "Potato___Early_blight", "Potato___healthy", "Potato___Late_blight",
    "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_healthy",
    "Tomato_Late_blight", "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus", "Tomato__Tomato_YellowLeaf__Curl_Virus"
]
# Human-friendly disease advice
DISEASE_ADVICE = {
    "Early_blight": {
        "en": "Early blight (Alternaria). Apply Mancozeb 75WP at 2g/liter. Remove infected leaves. Avoid overhead watering.",
        "ur": "ابتدائی جھلساؤ۔ مینکوزیب 75WP 2گرام فی لیٹر سپرے کریں۔ متاثرہ پتے ہٹائیں۔",
        "hi": "अर्ली ब्लाइट। Mancozeb 2g/लीटर स्प्रे करें। संक्रमित पत्तियां हटाएं।",
    },
    "Late_blight": {
        "en": "Late blight (Phytophthora) — very serious! Apply Metalaxyl+Mancozeb immediately. Destroy infected plants.",
        "ur": "دیر سے جھلساؤ — بہت خطرناک! فوری میٹالاکسل+مینکوزیب سپرے کریں۔",
        "hi": "लेट ब्लाइट — बहुत गंभीर! तुरंत Metalaxyl+Mancozeb स्प्रे करें।",
    },
    "Bacterial_spot": {
        "en": "Bacterial spot. Use copper-based bactericide. Remove infected parts. Avoid working when wet.",
        "ur": "بیکٹیریل دھبے۔ تانبے پر مبنی دوا استعمال کریں۔ گیلے وقت کھیت میں کام نہ کریں۔",
        "hi": "बैक्टीरियल स्पॉट। कॉपर बेस्ड बैक्टीरीसाइड प्रयोग करें।",
    },
    "Powdery_mildew": {
        "en": "Powdery mildew (fungal). Spray sulfur-based fungicide or potassium bicarbonate. Improve air circulation.",
        "ur": "سفید پاؤڈری پھپھوندی۔ گندھک والی دوا سپرے کریں۔ ہوا کی آمدورفت بہتر کریں۔",
        "hi": "पाउडरी मिल्ड्यू। सल्फर फंगीसाइड स्प्रे करें।",
    },
    "healthy": {
        "en": "✅ Great news! Your crop appears HEALTHY. Keep up current practices.",
        "ur": "✅ خوشخبری! آپ کی فصل صحت مند دکھتی ہے۔ موجودہ طریقے جاری رکھیں۔",
        "hi": "✅ बधाई! आपकी फसल स्वस्थ दिखती है।",
    },
}

_model = None


def _load_model():
    """Load crop disease model (lazy, once)."""
    global _model
    if _model is not None:
        return _model

    model = models.resnet50(pretrained=False)
    # model.fc = torch.nn.Linear(model.fc.in_features, len(DISEASE_CLASSES))



    model.fc = torch.nn.Sequential(
    torch.nn.Dropout(0.4),
    torch.nn.Linear(model.fc.in_features, 512),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.3),
    torch.nn.Linear(512, len(DISEASE_CLASSES))
)

    if os.path.exists(MODEL_PATH):
        print(f"🌿 Loading crop disease model from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("✅ Crop disease model loaded!")
    else:
        print("⚠️  No trained model found. Using pretrained features (download model to improve accuracy).")
        print(f"   Expected path: {MODEL_PATH}")
        print("   Download: python models/download_model.py")

    model = model.to(DEVICE)
    model.eval()
    _model = model
    return _model


def _preprocess(image: Image.Image) -> torch.Tensor:
    """Preprocess crop image for inference."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)


def diagnose_crop_disease(image: Image.Image, language: str, lang_code: str, context: str = "") -> str:
    """
    Diagnose crop disease from image.
    Returns advice in farmer's language.
    """
    try:
        model  = _load_model()
        tensor = _preprocess(image)

        with torch.no_grad():
            output = model(tensor)
            probs  = F.softmax(output, dim=1)[0]
            top3   = torch.topk(probs, 3)

        top_class = DISEASE_CLASSES[top3.indices[0].item()]
        top_conf  = top3.values[0].item() * 100

        # Parse disease name
        # parts    = top_class.split("___")

        parts    = top_class.split("__") if "__" in top_class else top_class.split("_")
        crop     = parts[0].replace("_", " ")
        disease  = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"

        # Get language for advice
        lang_map = {"ur": "ur", "hi": "hi", "pa": "hi", "bn": "en", "sw": "en", "en": "en"}
        resp_lang = lang_map.get(lang_code, "en")

        # Find matching advice
        advice_key = None
        for key in DISEASE_ADVICE:
            if key.lower() in top_class.lower():
                advice_key = key
                break

        if advice_key:
            advice = DISEASE_ADVICE[advice_key].get(resp_lang, DISEASE_ADVICE[advice_key]["en"])
        else:
            advice = {
                "en": f"Detected: {disease} on {crop}. Consult local agricultural officer for specific treatment.",
                "ur": f"شناخت: {crop} پر {disease}۔ مخصوص علاج کے لیے زرعی ماہر سے رابطہ کریں۔",
                "hi": f"पहचान: {crop} पर {disease}। स्थानीय कृषि अधिकारी से सलाह लें।",
            }.get(resp_lang, f"Detected: {disease} on {crop}.")

        # Build full response
        top3_text = "\n".join([
            f"  {i+1}. {DISEASE_CLASSES[top3.indices[i].item()].replace('___', ' - ').replace('_',' ')} ({top3.values[i].item()*100:.1f}%)"
            for i in range(3)
        ])

        if context:
            context_note = f"\n📍 Context provided: {context}\n"
        else:
            context_note = ""

        return (
            f"🔬 **AI Analysis** ({top_conf:.1f}% confidence)\n"
            f"🌿 Crop: {crop}\n"
            f"🦠 Disease: {disease}\n"
            f"{context_note}\n"
            f"---\n"
            f"{advice}\n\n"
            f"📊 Top 3 predictions:\n{top3_text}"
        )

    except Exception as e:
        print(f"❌ Vision error: {e}")
        return (
            "⚠️ Could not analyze image automatically. "
            "Please describe the symptoms verbally using the Voice or Text tab. "
            f"Error: {str(e)}"
        )
