from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

from model import predict_image   # model.py se import

app = FastAPI()

# ⭐ YEH ADD KARNA HAI (home route)
@app.get("/")
def home():
    return {"message": "AI vs Human Detector server chal raha hai"}

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# prediction route
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    return predict_image(image)