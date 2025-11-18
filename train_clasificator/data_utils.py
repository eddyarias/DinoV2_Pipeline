import os
import sys
from typing import Dict, Tuple, List
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from train_clasificator.transforms import get_train_test_transforms

from train_clasificator.config import (
    DATASET_DIR, IMG_SIZE, TEST_SIZE, VAL_SIZE_IN_TEMP, SEED, MAX_IMAGES_PER_CLASS, UPSAMPLE_TRAIN,
    BASE_MODEL, VERBOSE_LOAD, SIAMESE, SIAMESE_LOSS,
    LIST_FILES_DIR, TEST_LIST_SIZE, VAL_LIST_SIZE
)

def load_dataset() -> Tuple[List[str], np.ndarray, Dict[int, int], Dict[int, int]]:
    paths, labels = [], []

    if not os.path.isdir(DATASET_DIR):
        print(f"Directorio de dataset no encontrado: {DATASET_DIR}")
        sys.exit(1)

    class_map: Dict[str, int] = {}
    next_cid = 0

    progress = None
    if VERBOSE_LOAD:
        try:
            from tqdm import tqdm  # type: ignore
            progress = None  # will create after total known
        except Exception:
            progress = False

    total_imgs_est = 0
    for dirpath, dirnames, filenames in os.walk(DATASET_DIR):
        rel_path = os.path.relpath(dirpath, DATASET_DIR)
        if rel_path == ".":
            continue
        img_files = [f for f in sorted(filenames)
                     if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tiff", ".webp"))]
        if not img_files:
            continue
        total_imgs_est += min(len(img_files), int(MAX_IMAGES_PER_CLASS))

    if VERBOSE_LOAD and progress is not False and total_imgs_est > 0:
        from tqdm import tqdm  # type: ignore
        progress = tqdm(total=total_imgs_est, desc="Cargando imágenes", unit="img")

    for dirpath, dirnames, filenames in os.walk(DATASET_DIR):
        rel_path = os.path.relpath(dirpath, DATASET_DIR)
        if rel_path == ".":
            continue

        img_files = [f for f in sorted(filenames)
                     if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tiff", ".webp"))]
        if not img_files:
            continue
        key = rel_path.replace(os.sep, "/")
        if key not in class_map:
            class_map[key] = next_cid
            next_cid += 1
        cid = class_map[key]

        count = 0
        for fname in img_files:
            if count >= MAX_IMAGES_PER_CLASS:
                break
            path = os.path.join(dirpath, fname)
            # don't open image now, just append path
            paths.append(path)
            labels.append(cid)
            count += 1
            if progress is not None and progress is not False:
                progress.update(1)
            elif VERBOSE_LOAD and progress is False and (len(paths) % 100 == 0):
                print(f"Indexadas {len(paths)} imágenes...")

    if len(paths) == 0:
        print("No se encontraron imágenes. Verifique la estructura del dataset y las extensiones de los archivos.")
        sys.exit(1)

    if progress is not None and progress is not False:
        progress.close()

    labels = np.array(labels)
    # build ordered class_names list from class_map
    class_names = [None] * len(class_map)
    for k, v in class_map.items():
        class_names[v] = k
    class_names = np.array(class_names)

    return paths, labels, class_names, {}


def load_dataset_from_list_files() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], np.ndarray, Dict[int, int], Dict[int, int]]:
    """Carga dataset desde archivos de splits predefinidos.

    Espera tres archivos: train.txt, validation.txt, test.txt dentro de LIST_FILES_DIR (o DATASET_DIR si LIST_FILES_DIR es None).
    Formato por línea: <ruta_imagen> <label_int>
    Las rutas pueden ser absolutas o relativas a DATASET_DIR.
    Devuelve los tres conjuntos y el mapeo de etiquetas remapeado a rango continuo.
    """
    splits_dir = LIST_FILES_DIR if LIST_FILES_DIR else DATASET_DIR
    train_fp = os.path.join(splits_dir, "train.txt")
    val_fp = os.path.join(splits_dir, "validation.txt")
    test_fp = os.path.join(splits_dir, "test.txt")

    for f in (train_fp, val_fp, test_fp):
        if not os.path.exists(f):
            raise FileNotFoundError(f"Archivo de split no encontrado: {f}")

    def _read_split(path_file: str) -> Tuple[List[str], List[int]]:
        img_paths: List[str] = []
        lbls: List[int] = []
        # Aplicar límite MAX_IMAGES_PER_CLASS también cuando se usan archivos de lista
        per_class_counts: Dict[int, int] = {}
        with open(path_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue  # línea inválida
                label_str = parts[-1]
                img_path = " ".join(parts[:-1])  # permitir espacios en ruta (poco común)
                try:
                    label_int = int(label_str)
                except ValueError:
                    # si la última parte no es int se intenta segunda estrategia: primera parte ruta, segunda etiqueta
                    if len(parts) == 2:
                        img_path = parts[0]
                        try:
                            label_int = int(parts[1])
                        except ValueError:
                            continue
                    else:
                        continue
                # Verificar límite por clase
                current = per_class_counts.get(label_int, 0)
                if current >= int(MAX_IMAGES_PER_CLASS):
                    continue
                # resolver ruta relativa
                if not os.path.isabs(img_path):
                    img_path_full = os.path.join(DATASET_DIR, img_path)
                else:
                    img_path_full = img_path
                img_paths.append(img_path_full)
                lbls.append(label_int)
                per_class_counts[label_int] = current + 1
        return img_paths, lbls


    train_paths, train_labels = _read_split(train_fp)
    val_paths, val_labels = _read_split(val_fp)
    test_paths, test_labels = _read_split(test_fp)

    # Si se usa MAX_IMAGES_PER_CLASS, limitar test y val a proporciones del tamaño de train por clase
    if MAX_IMAGES_PER_CLASS is not None and len(train_paths) > 0:
        import collections
        # Contar imágenes por clase en train
        train_count_per_class = collections.Counter(train_labels)
        # Limitar val y test por clase
        def limit_split(paths, labels, split_prop):
            per_class = collections.defaultdict(list)
            for p, l in zip(paths, labels):
                per_class[l].append(p)
            new_paths, new_labels = [], []
            for l, plist in per_class.items():
                n = int(round(train_count_per_class[l] * split_prop))
                if n < 1:
                    n = 1 if len(plist) > 0 else 0
                new_paths.extend(plist[:n])
                new_labels.extend([l]*min(n, len(plist)))
            return new_paths, new_labels
        val_paths, val_labels = limit_split(val_paths, val_labels, VAL_LIST_SIZE)
        test_paths, test_labels = limit_split(test_paths, test_labels, TEST_LIST_SIZE)

    if not train_paths:
        raise RuntimeError("train.txt está vacío o inválido")

    # Combinar para remap
    all_labels = np.array(train_labels + val_labels + test_labels)
    unique = np.unique(all_labels)
    label_map = {old: i for i, old in enumerate(unique)}
    inv_label_map = {i: old for old, i in label_map.items()}

    def _apply_map(paths_list: List[str], labels_list: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        mapped = np.array([label_map[l] for l in labels_list])
        return np.array(paths_list), mapped

    train_set = _apply_map(train_paths, train_labels)
    val_set = _apply_map(val_paths, val_labels)
    test_set = _apply_map(test_paths, test_labels)
    all_labels_mapped = np.array([label_map[l] for l in all_labels])
    return train_set, val_set, test_set, all_labels_mapped, label_map, inv_label_map


def remap_labels(labels: np.ndarray):
    unique = np.unique(labels)
    label_map = {old: i for i, old in enumerate(unique)}
    inv_label_map = {i: old for old, i in label_map.items()}
    labels_mapped = np.array([label_map[l] for l in labels])
    return labels_mapped, label_map, inv_label_map


def _can_stratify(y: np.ndarray) -> bool:
    counts = np.bincount(y)
    counts = counts[counts > 0]
    return counts.size > 0 and np.min(counts) >= 2


def split_sets(X: np.ndarray, labels_mapped: np.ndarray):
    can_stratify_all = _can_stratify(labels_mapped)
    if not can_stratify_all:
        print("Advertencia: no hay suficientes muestras por clase para estratificar el primer split.")

    X_arr = np.array(X)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_arr, labels_mapped, test_size=TEST_SIZE, random_state=SEED,
        stratify=(labels_mapped if can_stratify_all else None)
    )

    can_stratify_temp = _can_stratify(y_temp)
    if not can_stratify_temp:
        print("Advertencia: no hay suficientes muestras en el conjunto temporal para estratificar val/test.")

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE_IN_TEMP, random_state=SEED,
        stratify=(y_temp if can_stratify_temp else None)
    )

    if UPSAMPLE_TRAIN:
        unique, counts = np.unique(y_train, return_counts=True)
        max_count = np.max(counts)
        idxs = []
        for u, c in zip(unique, counts):
            idx = np.where(y_train == u)[0]
            reps = max_count - c
            if reps > 0:
                idx = np.concatenate([idx, np.random.choice(idx, reps, replace=True)])
            idxs.append(idx)
        idxs = np.concatenate(idxs)
        X_train, y_train = X_train[idxs], y_train[idxs]
        p = np.random.permutation(len(X_train))
        X_train, y_train = X_train[p], y_train[p]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


class FileImageDataset(Dataset):
    """Lazily load images from disk given a list/array of file paths and labels."""
    def __init__(self, X_paths, y: np.ndarray, transform=None):
        self.X_paths = list(X_paths)
        self.y = np.array(y)
        self.transform = transform

    def __len__(self):
        return len(self.X_paths)

    def __getitem__(self, idx):
        path = self.X_paths[int(idx)]
        label = int(self.y[int(idx)])
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            # On read errors return a black image of target size
            print(f"Warning: failed to open {path}: {e}. Returning blank image.")
            pil = Image.new("RGB", IMG_SIZE[::-1], (0, 0, 0))

        if self.transform is not None:
            tensor = self.transform(pil)
        else:
            tensor = T.ToTensor()(pil)
        return tensor, label


class PairDataset(Dataset):
    """Yield tuple: (img1, img2), label (1 same, 0 different)"""
    def __init__(self, X_paths, y: np.ndarray, transform=None, pos_prob=0.5):
        self.X_paths = list(X_paths)
        self.y = np.array(y)
        self.transform = transform
        self.pos_prob = pos_prob
        # build index per class
        self.class_to_idxs = {}
        for i, lab in enumerate(self.y):
            self.class_to_idxs.setdefault(int(lab), []).append(i)

    def __len__(self):
        return len(self.X_paths)

    def _load(self, idx):
        path = self.X_paths[int(idx)]
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as e:
            pil = Image.new("RGB", IMG_SIZE[::-1], (0, 0, 0))
        if self.transform is not None:
            return self.transform(pil)
        return T.ToTensor()(pil)

    def __getitem__(self, idx):
        anchor = self._load(idx)
        anchor_label = int(self.y[int(idx)])
        # decide positive or negative
        if np.random.rand() < self.pos_prob and len(self.class_to_idxs[anchor_label]) > 1:
            # positive
            choices = [i for i in self.class_to_idxs[anchor_label] if i != int(idx)]
            j = np.random.choice(choices)
            label = 1
        else:
            # negative
            other_classes = [c for c in self.class_to_idxs.keys() if c != anchor_label]
            jclass = np.random.choice(other_classes)
            j = np.random.choice(self.class_to_idxs[jclass])
            label = 0
        other = self._load(j)
        return (anchor, other), label


class TripletDataset(Dataset):
    """Yield tuple: (anchor, positive, negative), label unused (0)"""
    def __init__(self, X_paths, y: np.ndarray, transform=None):
        self.X_paths = list(X_paths)
        self.y = np.array(y)
        self.transform = transform
        self.class_to_idxs = {}
        for i, lab in enumerate(self.y):
            self.class_to_idxs.setdefault(int(lab), []).append(i)

    def __len__(self):
        return len(self.X_paths)

    def _load(self, idx):
        path = self.X_paths[int(idx)]
        try:
            pil = Image.open(path).convert("RGB")
        except Exception:
            pil = Image.new("RGB", IMG_SIZE[::-1], (0, 0, 0))
        if self.transform is not None:
            return self.transform(pil)
        return T.ToTensor()(pil)

    def __getitem__(self, idx):
        anchor = self._load(idx)
        anchor_label = int(self.y[int(idx)])
        # positive
        pos_choices = [i for i in self.class_to_idxs[anchor_label] if i != int(idx)]
        if not pos_choices:
            pos = int(idx)
        else:
            pos = np.random.choice(pos_choices)
        # negative
        other_classes = [c for c in self.class_to_idxs.keys() if c != anchor_label]
        if not other_classes:
            neg = pos
        else:
            neg_class = np.random.choice(other_classes)
            neg = np.random.choice(self.class_to_idxs[neg_class])
        positive = self._load(pos)
        negative = self._load(neg)
        return (anchor, positive, negative), 0


def _build_transforms(img_size: Tuple[int, int]):
    # Delegate to centralized transforms module
    return get_train_test_transforms(BASE_MODEL, img_size)


def make_torch_dataloaders(train, val, test, batch_size: int):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = train, val, test
    train_tfms, test_tfms = _build_transforms(IMG_SIZE)
    if SIAMESE:
        if SIAMESE_LOSS == "triplet":
            ds_train = TripletDataset(X_train, y_train, transform=train_tfms)
            ds_val = TripletDataset(X_val, y_val, transform=test_tfms)
            ds_test = TripletDataset(X_test, y_test, transform=test_tfms)
        else:
            ds_train = PairDataset(X_train, y_train, transform=train_tfms)
            ds_val = PairDataset(X_val, y_val, transform=test_tfms)
            ds_test = PairDataset(X_test, y_test, transform=test_tfms)
    else:
        ds_train = FileImageDataset(X_train, y_train, transform=train_tfms)
        ds_val = FileImageDataset(X_val, y_val, transform=test_tfms)
        ds_test = FileImageDataset(X_test, y_test, transform=test_tfms)
    # Optimize DataLoader for GPU throughput
    use_cuda = torch.cuda.is_available()
    num_workers = min(max(1, (os.cpu_count() or 1) - 1), 8)
    pin = bool(use_cuda)
    prefetch = 4 if use_cuda else 2

    # ensure each worker gets a different random seed so augmentations differ
    def _worker_init_fn(worker_id):
        seed = int(np.random.randint(0, 2**31 - 1))
        np.random.seed(seed + worker_id)
        try:
            import random as py_random
            py_random.seed(seed + worker_id)
        except Exception:
            pass
        try:
            torch.manual_seed(seed + worker_id)
        except Exception:
            pass

    train_dl = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=bool(num_workers > 0),
    prefetch_factor=prefetch,
    worker_init_fn=_worker_init_fn,
        drop_last=True,
    )
    val_dl = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=bool(num_workers > 0),
        prefetch_factor=prefetch,
        worker_init_fn=_worker_init_fn,
    )
    test_dl = DataLoader(
        ds_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=bool(num_workers > 0),
        prefetch_factor=prefetch,
        worker_init_fn=_worker_init_fn,
    )
    class_names = [str(i) for i in sorted(np.unique(y_train))] if not SIAMESE else [str(i) for i in sorted(np.unique(y_train))]
    for dl in (train_dl, val_dl, test_dl):
        setattr(dl, "class_names", class_names)
    return train_dl, val_dl, test_dl