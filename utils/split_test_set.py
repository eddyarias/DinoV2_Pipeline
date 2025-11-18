"""Mover un porcentaje de imágenes por clase desde DATASET_DIR a Datasets/test/ manteniendo estructura.

Uso (desde la raíz del repo):
    python utils/split_test_set.py [--dataset-dir PATH] [--fraction 0.1] [--dest-name test] [--dry-run] [--seed SEED]

Comportamiento:
 - Detecta `Datasets` en la ruta de `DATASET_DIR` y crea `Datasets/<dest-name>/...` preservando la estructura de subcarpetas de clases.
 - Mueve archivos (shutil.move). No copia.
 - Usa semilla para reproducibilidad.
"""
from __future__ import annotations
import os
import random
import shutil
import argparse
from math import ceil
from typing import List

try:
    from train_clasificator import config as cfg
except Exception:
    cfg = None


def find_datasets_root(path: str) -> str:
    """Return the path up to and including the first directory named 'Datasets' in the ancestry of path.
    If not found, returns the parent directory of path.
    """
    p = os.path.abspath(path)
    parts = p.split(os.sep)
    # look for part named 'Datasets' (case-sensitive as user used that)
    if 'Datasets' in parts:
        idx = parts.index('Datasets')
        root = os.sep.join(parts[: idx + 1])
        return root
    # fallback: parent of provided path
    return os.path.dirname(p)


def list_image_files(folder: str) -> List[str]:
    """Recursively find image files under `folder` and return absolute paths.

    Recognizes common image extensions. If you need other types, extend the tuple.
    """
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
    files: List[str] = []
    for root, _, filenames in os.walk(folder):
        for fname in filenames:
            if fname.lower().endswith(exts):
                files.append(os.path.join(root, fname))
    return files


def move_split(dataset_dir: str, fraction: float = 0.1, dest_name: str = 'test', dry_run: bool = False, seed: int | None = None) -> dict:
    random_seed = seed if seed is not None else (getattr(cfg, 'SEED', None) or 42)
    random.seed(random_seed)

    dataset_dir = os.path.abspath(dataset_dir)
    ds_root = find_datasets_root(dataset_dir)
    dest_root = os.path.join(os.path.dirname(ds_root), os.path.basename(ds_root))
    # If find_datasets_root returned a path ending with 'Datasets', create dest under that path
    # final destination: <Datasets root>/<dest_name>/... preserving class folders relative to dataset_dir's parent
    datasets_root = ds_root
    dest_base = os.path.join(datasets_root, dest_name)

    stats = {'moved': 0, 'classes': 0, 'per_class': {}}

    # Walk first level: assume dataset_dir/{class}/images
    # If dataset_dir itself contains class subfolders, use them
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"DATASET_DIR no existe: {dataset_dir}")

    class_dirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    if not class_dirs:
        raise RuntimeError(f"No se encontraron subcarpetas de clase en {dataset_dir}")

    for cls in class_dirs:
        cls_src = os.path.join(dataset_dir, cls)
        img_files = list_image_files(cls_src)
        n = len(img_files)
        if n == 0:
            stats['per_class'][cls] = {'n': 0, 'moved': 0}
            continue
        k = max(1, int(round(n * fraction))) if n >= 10 else max(1, int(round(n * fraction)))
        # ensure k not exceed n
        k = min(k, n)
        sampled = random.sample(img_files, k)
        # preserve relative path under dataset_dir when moving
        # e.g., if src is dataset_dir/cls/sub/a.jpg -> dest will be Datasets/<dest_name>/cls/sub/a.jpg
        if not dry_run:
            # ensure top-level class dir exists
            os.makedirs(os.path.join(dest_base, cls), exist_ok=True)
        moved = 0
        for src in sampled:
            rel = os.path.relpath(src, dataset_dir)
            dst = os.path.join(dest_base, rel)
            dst_dir = os.path.dirname(dst)
            if not dry_run:
                os.makedirs(dst_dir, exist_ok=True)
            if dry_run:
                print(f"[DRY] mv {src} -> {dst}")
            else:
                shutil.move(src, dst)
            moved += 1
        stats['per_class'][cls] = {'n': n, 'moved': moved}
        stats['moved'] += moved
        stats['classes'] += 1

    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mover porcentaje de imágenes por clase a Datasets/test manteniendo estructura')
    parser.add_argument('--dataset-dir', type=str, default=(getattr(cfg, 'DATASET_DIR', None) if cfg is not None else None), help='Ruta al dataset (usa train_clasificator.config.DATASET_DIR por defecto)')
    parser.add_argument('--fraction', type=float, default=0.1, help='Fracción a mover (default 0.1)')
    parser.add_argument('--dest-name', type=str, default='test', help='Nombre del directorio destino dentro de Datasets (default: test)')
    parser.add_argument('--dry-run', action='store_true', help='Mostrar acciones sin mover archivos')
    parser.add_argument('--seed', type=int, default=(getattr(cfg, 'SEED', None) if cfg is not None else 42), help='Semilla para selección aleatoria')
    args = parser.parse_args()

    if not args.dataset_dir:
        print('ERROR: --dataset-dir no proporcionado y train_clasificator.config.DATASET_DIR no está disponible')
        raise SystemExit(1)

    print(f"Dataset origen: {args.dataset_dir}")
    print(f"Fracción a mover: {args.fraction}")
    if args.dry_run:
        print("Modo dry-run: no se moverán archivos")

    result = move_split(args.dataset_dir, fraction=args.fraction, dest_name=args.dest_name, dry_run=args.dry_run, seed=args.seed)
    print('Resumen:')
    print(f"  Clases procesadas: {result['classes']}")
    print(f"  Archivos movidos en total: {result['moved']}")
    for cls, info in result['per_class'].items():
        print(f"    - {cls}: {info['moved']}/{info['n']}")


aws s3 cp C:/Users/eddyarias/Sovos/Sovos-Per-Emp/Desarrollo/Datasets/data_clasificadorTipoLadoDocumento/data_augmented s3://share-privately/datasets/data_document_side_country --recursive 