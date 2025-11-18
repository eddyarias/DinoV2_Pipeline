import os
import random
import argparse
from typing import List, Tuple

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}


def is_image_file(filename: str) -> bool:
    return any(filename.lower().endswith(ext) for ext in IMAGE_EXTENSIONS)


def collect_image_dirs(root_dir: str) -> List[Tuple[str, List[str]]]:
    """
    Recorre el arbol y retorna lista de tuplas (dir_absoluto, [imagenes_absolutas])
    Filtra solo los directorios que contienen al menos 1 imagen.
    """
    results = []
    for dirpath, _, filenames in os.walk(root_dir):
        images = [os.path.join(dirpath, f) for f in filenames if is_image_file(f)]
        if images:
            # excluir carpeta de outputs por seguridad
            if 'outputs' in dirpath.split(os.sep):
                continue
            results.append((dirpath, images))
    return results


def prune_directory(dirpath: str, image_paths: List[str], max_images: int, dry_run: bool, seed: int | None) -> dict:
    """
    Si hay más de max_images, elimina aleatoriamente el excedente.
    Retorna métricas: {"dir": str, "antes": int, "despues": int, "eliminadas": int}
    """
    if seed is not None:
        random.seed(seed)
    count = len(image_paths)
    if count <= max_images:
        return {"dir": dirpath, "antes": count, "despues": count, "eliminadas": 0}

    # escoger cuáles mantener
    random.shuffle(image_paths)
    keep = set(image_paths[:max_images])
    to_delete = [p for p in image_paths if p not in keep]

    if not dry_run:
        for p in to_delete:
            try:
                os.remove(p)
            except Exception as e:
                print(f"[WARN] No se pudo eliminar {p}: {e}")
    else:
        for p in to_delete[:3]:  # mostrar muestra
            print(f"[DRY-RUN] Ejemplo a eliminar: {p}")

    return {
        "dir": dirpath,
        "antes": count,
        "despues": min(count, max_images),
        "eliminadas": len(to_delete)
    }


def main():
    parser = argparse.ArgumentParser(description="Eliminar aleatoriamente excedente de imágenes por carpeta/clase.")
    parser.add_argument("root_dir", help="Directorio raíz del dataset")
    parser.add_argument("--max", dest="max_images", type=int, default=2200, help="Máximo de imágenes a conservar por clase (default=2200)")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reproducibilidad del muestreo aleatorio")
    parser.add_argument("--dry-run", action="store_true", help="No elimina nada, solo reporta")
    parser.add_argument("--min", dest="min_images", type=int, default=None, help="Opcional: descartar carpetas con menos de este número (no tocar)")

    args = parser.parse_args()

    root_dir = os.path.abspath(args.root_dir)
    if not os.path.isdir(root_dir):
        raise SystemExit(f"Directorio inválido: {root_dir}")

    print(f"Root: {root_dir}")
    print(f"Máximo por clase: {args.max_images}")
    print(f"Dry-run: {args.dry_run}")

    pairs = collect_image_dirs(root_dir)
    if not pairs:
        print("No se encontraron directorios con imágenes.")
        return

    total_dirs = len(pairs)
    print(f"Directorios con imágenes detectados: {total_dirs}")

    global_removed = 0
    reports: List[dict] = []

    for dirpath, images in pairs:
        if args.min_images is not None and len(images) < args.min_images:
            continue  # saltar si se puso un mínimo y no lo alcanza
        rep = prune_directory(dirpath, images, args.max_images, args.dry_run, args.seed)
        if rep["eliminadas"] > 0:
            rel = os.path.relpath(dirpath, root_dir)
            print(f" - {rel}: {rep['antes']} -> {rep['despues']} (eliminadas {rep['eliminadas']})")
        reports.append(rep)
        global_removed += rep["eliminadas"]

    # Resumen
    touched = sum(1 for r in reports if r["eliminadas"] > 0)
    print("\nResumen:")
    print(f" Carpetas procesadas: {total_dirs}")
    print(f" Carpetas con recorte: {touched}")
    print(f" Imágenes eliminadas{' (simulado)' if args.dry_run else ''}: {global_removed}")

    if args.dry_run:
        print("Ejecuta sin --dry-run para aplicar los cambios.")


if __name__ == "__main__":
    main()
