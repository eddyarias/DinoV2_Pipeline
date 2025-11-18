import os
import numpy as np
import torch
from train_clasificator.data_utils import load_dataset, remap_labels, split_sets, make_torch_dataloaders, load_dataset_from_list_files
from train_clasificator.model_builder import build_model, load_checkpoint_into_model
from train_clasificator.trainer import train, evaluate, plot_history, confusion_matrices

from train_clasificator.config import (
    BATCH_SIZE, OUTPUT_DIR, BASE_MODEL, 
    SIAMESE, PRELOAD_CHECKPOINT, DEVICE,
    USE_LIST_FILES
)

def main():

    if USE_LIST_FILES:
        print("Cargando splits desde archivos de lista...")
        train_set, val_set, test_set, labels_all_mapped, label_map, inv_label_map = load_dataset_from_list_files()
        num_classes = len(np.unique(labels_all_mapped))
        print(f"Clases detectadas (listas): {num_classes}")
        print("Train:", train_set[0].shape, "Val:", val_set[0].shape, "Test:", test_set[0].shape)
    else:
        print("Cargando y preparando datos (indexando en disco)...")
        paths, labels, _, _ = load_dataset()
        print("Dataset total (rutas):", len(paths), labels.shape)
        labels_mapped, label_map, inv_label_map = remap_labels(labels)
        num_classes = len(np.unique(labels_mapped))
        print(f"Clases detectadas: {num_classes}")
        train_set, val_set, test_set = split_sets(paths, labels_mapped)
        print("Train:", train_set[0].shape)
        print("Val:", val_set[0].shape)
        print("Test:", test_set[0].shape)

    # use batch size from config
    train_dl, val_dl, test_dl = make_torch_dataloaders(train_set, val_set, test_set, BATCH_SIZE)

    # Modelo
    model = build_model(num_classes)
    # resolve device from config
    if DEVICE == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
    if PRELOAD_CHECKPOINT:
        if not os.path.exists(PRELOAD_CHECKPOINT):
            raise FileNotFoundError(f"Checkpoint not found: {PRELOAD_CHECKPOINT}")
        print(f"Cargando checkpoint desde {PRELOAD_CHECKPOINT} antes de entrenar...")
        try:
            load_checkpoint_into_model(model, PRELOAD_CHECKPOINT, device=device)
            print("Checkpoint cargado correctamente.")
        except Exception as e:
            raise RuntimeError(f"Fallo al cargar checkpoint: {e}")
    else:
        # move model to selected device
        model.to(device)

    # Entrenar
    history = train(model, train_dl, val_dl, test_dl)

    # Plots
    plot_history(history)

    # Evaluar
    if not SIAMESE:
        test_loss, test_acc = evaluate(model, test_dl)
        print(f"Precisión en TEST: {test_acc:.2f}")

        # Matriz de confusión en test
        confusion_matrices(model, test_dl)
    else:
        print("Entrenamiento siamés completado. Use infer_image.py o extracción de embeddings para evaluación downstream.")

if __name__ == "__main__":
    main()