import os
import sys
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

from config import IMG_SIZE, BASE_MODEL, DINO_IMAGE_SIZE
from model_builder import build_model

MODEL_PATH = "./outputs/best_model.pth"


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_image(image_path):
    if not os.path.isfile(image_path):
        print(f"Archivo no encontrado: {image_path}")
        return
    num_classes = int(os.environ.get("NUM_CLASSES", 62))
    model = build_model(num_classes)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=_device()))
    model.eval().to(_device())

    if str(BASE_MODEL).lower() == "dinov2":
        H = W = int(DINO_IMAGE_SIZE)
        tfm = T.Compose([
            T.Resize((H, W)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    else:
        tfm = T.Compose([
            T.Resize(IMG_SIZE),
            T.ToTensor(),
        ])
    img = Image.open(image_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(_device())
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        class_idx = int(probs.argmax())
    print(f"Imagen: {image_path}")
    print(f"Clase predicha: {class_idx}")
    print(f"Probabilidades: {probs}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python infer_image.py <ruta_imagen>")
        sys.exit(1)
    image_path = sys.argv[1]
    infer_image(image_path)

