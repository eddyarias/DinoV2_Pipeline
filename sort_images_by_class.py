import os
import sys
import shutil
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from train_clasificator.config import IMG_SIZE, BASE_MODEL, DINO_IMAGE_SIZE
from train_clasificator.model_builder import build_model

MODEL_PATH = "./resultados/outputs_dinov2_siamese_8/best_model.pth"

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(num_classes: int):
    model = build_model(num_classes)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=_device()))
    return model.eval().to(_device())


def predict_and_sort_images(input_dir, num_classes: int):
    if not os.path.exists(input_dir):
        print(f"Error: directorio no encontrado: {input_dir}")
        return
    model = _load_model(num_classes)

    # create destination class folders (optional, we also create on demand)
    for i in range(num_classes):
        os.makedirs(os.path.join(input_dir, f"clase_{i}"), exist_ok=True)

    if str(BASE_MODEL).lower() == "dinov2":
        H = W = int(DINO_IMAGE_SIZE)
        tfm = T.Compose([T.Resize((H, W)), T.ToTensor(), T.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])])
    else:
        tfm = T.Compose([T.Resize(IMG_SIZE), T.ToTensor()])

    processed = 0
    # Use scandir to iterate only top-level entries and avoid descending into created class dirs
    for entry in os.scandir(input_dir):
        if not entry.is_file():
            # skip directories (e.g. the class folders) and other non-files
            continue
        fname = entry.name
        fpath = entry.path

        # defensive: skip files that are already inside a 'clase_' directory
        parent_name = os.path.basename(os.path.dirname(os.path.abspath(fpath)))
        if parent_name.startswith("clase_"):
            continue

        if not fname.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tiff", ".webp")):
            continue

        try:
            if not os.path.exists(fpath):
                print(f"Archivo no encontrado (se saltará): {fpath}")
                continue

            img = Image.open(fpath).convert("RGB")
            x = tfm(img).unsqueeze(0).to(_device())
            with torch.no_grad():
                out = model(x)
                # if model returns embeddings or unexpected shape, skip classification
                if out.dim() == 1 or (out.dim() == 2 and out.shape[1] == 1):
                    print(f"Modelo no devuelve logits/softmax adecuados (shape={out.shape}) para '{fname}', omitiendo.")
                    continue
                pred = torch.softmax(out, dim=1)[0]
                class_idx = int(pred.argmax().item())

            dest_dir = os.path.join(input_dir, f"clase_{class_idx}")
            os.makedirs(dest_dir, exist_ok=True)
            base, ext = os.path.splitext(fname)
            dest_path = os.path.join(dest_dir, fname)
            n = 1
            while os.path.exists(dest_path):
                dest_path = os.path.join(dest_dir, f"{base}_{n}{ext}")
                n += 1
            shutil.move(fpath, dest_path)
            processed += 1
        except FileNotFoundError:
            print(f"File not found when processing {fpath}, skipping.")
        except Exception as e:
            print(f"Error procesando {fname}: {e}")

    print(f"Procesadas: {processed} imágenes. Clases: {num_classes}")


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"Error: modelo no encontrado en {MODEL_PATH}")
        sys.exit(1)
    predict_and_sort_images("/mnt/c/Users/eddyarias/Sovos/Sovos-Per-Emp/Desarrollo/Datasets/data_clasificadorTipoLadoDocumento/data_original/mex/2/front", 10)
    #predict_and_sort_images("/mnt/c/Users/eddyarias/Sovos/Sovos-Per-Emp/Desarrollo/Repositorios/token_retrival/PER3/front", 10)
    #predict_and_sort_images("C:\\Users\\eddyarias\\Sovos\\Sovos-Per-Emp\\Desarrollo\\Repositorios\\token_retrival\\PER6\\front", 10)
