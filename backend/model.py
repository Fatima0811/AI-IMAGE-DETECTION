import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_IDENTIFIER = "Ateeqq/ai-vs-human-image-detector"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("🔵 Step 1: Loading processor...")
processor = AutoImageProcessor.from_pretrained(MODEL_IDENTIFIER)

print("🔵 Step 2: Loading model weights...")
model = SiglipForImageClassification.from_pretrained(MODEL_IDENTIFIER)

print("🔵 Step 3: Moving model to device:", device)
model.to(device)
model.eval()

print("✅ Model fully loaded and ready!")

def predict_image(image: Image.Image):
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    probs = torch.softmax(logits, dim=-1)
    idx = logits.argmax(-1).item()

    return {
        "label": model.config.id2label[idx],
        "confidence": round(probs[0, idx].item(), 4)
    }
