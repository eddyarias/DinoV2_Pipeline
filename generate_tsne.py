import os
import numpy as np
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from train_clasificator.data_utils import load_dataset, remap_labels, split_sets, FileImageDataset, _build_transforms
from train_clasificator.model_builder import build_model, load_checkpoint_into_model

from train_clasificator.config import (
    IMG_SIZE, BATCH_SIZE, OUTPUT_DIR, SIAMESE, 
    PRELOAD_CHECKPOINT, DEVICE, MAX_SAMPLES, 
    RANDOM_STATE, PERPLEXITY, INTERACTIVE
)

def extract_features(model: torch.nn.Module, dl: DataLoader, device: torch.device, siamese: bool):
    feats = []
    ys = []
    with torch.no_grad():
        for batch in dl:
            # batch from FileImageDataset should be (xb, yb)
            if isinstance(batch, (list, tuple)) and len(batch) >= 2 and isinstance(batch[0], torch.Tensor):
                xb, yb = batch[0], batch[1]
            else:
                # unexpected format
                continue
            xb = xb.to(device, non_blocking=True)
            with autocast(enabled=(device.type == 'cuda')):
                if siamese:
                    emb = model(xb)
                    f = emb.cpu().numpy()
                else:
                    # try to use backbone if available
                    backbone = getattr(model, "backbone", None)
                    pool = getattr(model, "pool", None)
                    if backbone is None:
                        # fallback to full model forward (may produce logits)
                        out = model(xb)
                        f = out.cpu().numpy()
                    else:
                        out = backbone(xb)
                        if isinstance(out, torch.Tensor):
                            if out.ndim == 4:
                                if pool is not None:
                                    out = pool(out).flatten(1)
                                else:
                                    out = out.flatten(1)
                            elif out.ndim == 3:
                                out = out.mean(dim=1)
                        f = out.cpu().numpy()
            feats.append(f)
            ys.append(yb.numpy())
    if len(feats) == 0:
        raise RuntimeError("No features were extracted from the dataset. Check dataloader/transform configuration.")
    feats = np.concatenate(feats, axis=0)
    ys = np.concatenate(ys, axis=0)
    return feats, ys


def main():
    # outputs
    out_dir = OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    # device from config
    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)

    print("Indexing dataset...")
    paths, labels, class_names, _ = load_dataset()
    labels_mapped, _, inv_label_map = remap_labels(labels)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_sets(paths, labels_mapped)

    # build a simple test DataLoader using repo transforms
    _, test_tfms = _build_transforms(IMG_SIZE)
    ds_test = FileImageDataset(X_test, y_test, transform=test_tfms)
    num_workers = min(max(1, (os.cpu_count() or 1) - 1), 8)
    test_dl = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=(device.type=='cuda'))

    num_classes = int(np.unique(labels_mapped).shape[0])
    print(f"Building model (num_classes={num_classes}) and loading checkpoint {PRELOAD_CHECKPOINT}")
    model = build_model(num_classes)
    if PRELOAD_CHECKPOINT:
        try:
            load_checkpoint_into_model(model, PRELOAD_CHECKPOINT, device)
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint: {e}")
    else:
        model.to(device)

    print("Extracting features (this runs on device:", device, ")")
    feats, ys = extract_features(model, test_dl, device, SIAMESE)

    # subsample if requested
    if MAX_SAMPLES is not None and feats.shape[0] > MAX_SAMPLES:
        idx = np.random.choice(feats.shape[0], MAX_SAMPLES, replace=False)
        feats = feats[idx]
        ys = ys[idx]

    print(f"Running t-SNE on {feats.shape[0]} samples (perplexity={PERPLEXITY})...")
    tsne = TSNE(n_components=2, perplexity=float(PERPLEXITY), random_state=RANDOM_STATE)
    X_2d = tsne.fit_transform(feats)
    # Build mapped class names (labels in dataset were remapped earlier) if available
    mapped_class_names = None
    try:
        if class_names is not None and inv_label_map is not None:
            num_classes = int(np.unique(labels_mapped).shape[0])
            mapped_class_names = [None] * num_classes
            for new_idx, orig_label in inv_label_map.items():
                try:
                    mapped_class_names[new_idx] = class_names[int(orig_label)]
                except Exception:
                    mapped_class_names[new_idx] = str(orig_label)
    except Exception:
        mapped_class_names = None

    # Default static PNG (preserve existing behavior)
    plt.figure(figsize=(10, 8))
    sc = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=ys, s=6, cmap='tab20')
    ck_name = os.path.basename(PRELOAD_CHECKPOINT) if PRELOAD_CHECKPOINT else 'model'
    plt.title(f"t-SNE {ck_name}")
    plt.colorbar(sc, shrink=0.75)
    out_path = os.path.join(out_dir, f"tsne_{os.path.splitext(ck_name)[0]}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"t-SNE saved to {out_path}")

    # Interactive options
    if INTERACTIVE == 'plotly':
        try:
            import pandas as _pd
            import plotly.express as px
            df = _pd.DataFrame({
                'x': X_2d[:, 0],
                'y': X_2d[:, 1],
                'label': ys
            })
            if mapped_class_names is not None:
                df['class_name'] = df['label'].apply(lambda l: mapped_class_names[int(l)] if int(l) < len(mapped_class_names) else str(l))
                color_col = 'class_name'
            else:
                df['class_name'] = df['label'].astype(str)
                color_col = 'class_name'
            fig = px.scatter(df, x='x', y='y', color=color_col, hover_data=['class_name'],
                             title=f"t-SNE {ck_name}", width=1000, height=800)
            out_html = os.path.join(out_dir, f"tsne_{os.path.splitext(ck_name)[0]}.html")
            fig.write_html(out_html)
            print(f"Interactive t-SNE (Plotly) saved to {out_html}")
        except Exception as e:
            print(f"Plotly interactive output failed: {e}. To enable install: pip install plotly pandas")

if __name__ == '__main__':
    main()