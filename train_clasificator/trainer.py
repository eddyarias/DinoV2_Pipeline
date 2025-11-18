import os
from typing import Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, precision_recall_fscore_support
import time
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import json
from train_clasificator.data_utils import FileImageDataset

from train_clasificator.config import (
    OUTPUT_DIR, LEARNING_RATE, EPOCHS, USE_EARLY_STOPPING, ES_PATIENCE,
    USE_MODEL_CHECKPOINT, CHECKPOINT_PATH,  
    CM_CELL_SIZE_INCH, CM_MIN_FIGSIZE, CM_DPI,
    SIAMESE, SIAMESE_LOSS, CONTRASTIVE_MARGIN, TRIPLET_MARGIN, USE_GRADIENT_ACCUMULATION, 
    GRADIENT_ACCUMULATION_STEPS, LR_SCHEDULER, LR_PATIENCE, LR_FACTOR, LR_MIN
)
# Performance knobs
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _evaluate_logits(model: nn.Module, dl: DataLoader) -> Tuple[float, float]:
    # simple wrapper to reuse in train flow
    return validate_epoch_logits(model, dl)


def validate_epoch_logits(model: nn.Module, dl: DataLoader) -> Tuple[float, float]:
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        try:
            num_batches = len(dl)
        except Exception:
            num_batches = None
        for xb, yb in tqdm(dl, total=num_batches, desc="Validación (logits)"):
            xb = xb.to(_device(), non_blocking=True)
            yb = yb.to(_device(), non_blocking=True)
            with autocast(enabled=torch.cuda.is_available(), dtype=torch.float16):
                logits = model(xb)
            loss = loss_fn(logits, yb)
            total_loss += float(loss.item()) * yb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += int((preds == yb).sum())
            total_n += yb.size(0)
    return total_loss / max(1, total_n), total_correct / max(1, total_n)


def train_epoch(model: nn.Module, train_dl: DataLoader, opt, loss_fn, scaler, accum_steps: int):
    model.train()
    device = _device()
    total_loss, total_correct, total_n = 0.0, 0, 0
    try:
        num_batches = len(train_dl)
    except Exception:
        num_batches = None
    # iterator with optional tqdm
    iterator = tqdm(train_dl, total=num_batches, desc="Entrenamiento", leave=False)
    for batch_idx, batch in enumerate(iterator):
        # zero grads once at the start of cycle
        if batch_idx == 0:
            opt.zero_grad(set_to_none=True)
        try:
            if SIAMESE:
                # reuse existing siamese logic for training batches (triplet or pair)
                data = None
                labels = None
                try:
                    data, labels = batch
                except Exception:
                    data = batch
                    labels = None

                if isinstance(data, (list, tuple)) and len(data) == 1 and isinstance(data[0], (list, tuple)):
                    data = data[0]

                if isinstance(data, (list, tuple)) and len(data) == 3 and all(isinstance(x, torch.Tensor) for x in data):
                    a, p, n = data
                    a = a.to(device, non_blocking=True)
                    p = p.to(device, non_blocking=True)
                    n = n.to(device, non_blocking=True)
                    with autocast(enabled=(device.type == 'cuda'), dtype=torch.float16):
                        emb_a = model(a)
                        emb_p = model(p)
                        emb_n = model(n)
                        loss = loss_fn(emb_a, emb_p, emb_n)
                    loss_to_backprop = loss / float(accum_steps)
                    scaler.scale(loss_to_backprop).backward()
                    if ((batch_idx + 1) % accum_steps) == 0:
                        # AMP: unscale before clipping
                        try:
                            scaler.unscale_(opt)
                        except Exception:
                            pass
                        # gradient clipping to stabilize metric-learning updates
                        try:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        except Exception:
                            pass
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                    batch_n = a.size(0)
                    total_loss += float(loss.item()) * batch_n

                elif isinstance(data, (list, tuple)) and len(data) == 2 and all(isinstance(x, torch.Tensor) for x in data):
                    a, b = data
                    if labels is None:
                        raise ValueError("Pair batch received but labels are missing. Expected ((a,b), labels).")
                    a = a.to(device, non_blocking=True)
                    b = b.to(device, non_blocking=True)
                    labels = torch.tensor(labels, device=device) if not isinstance(labels, torch.Tensor) else labels.to(device)
                    with autocast(enabled=(device.type == 'cuda'), dtype=torch.float16):
                        emb_a = model(a)
                        emb_b = model(b)
                        if SIAMESE_LOSS == "triplet":
                            loss = torch.tensor(0.0, device=device)
                        else:
                            loss = contrastive_loss(emb_a, emb_b, labels, float(CONTRASTIVE_MARGIN))
                    loss_to_backprop = loss / float(accum_steps)
                    scaler.scale(loss_to_backprop).backward()
                    if ((batch_idx + 1) % accum_steps) == 0:
                        try:
                            scaler.unscale_(opt)
                        except Exception:
                            pass
                        try:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        except Exception:
                            pass
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                    batch_n = a.size(0)
                    total_loss += float(loss.item()) * batch_n
                else:
                    raise ValueError(f"Unrecognized siamese batch format: {type(batch)} / {type(data)}")
                total_n += batch_n

            else:
                xb, yb = batch
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with autocast(enabled=(device.type == 'cuda'), dtype=torch.float16):
                    logits = model(xb)
                    loss = loss_fn(logits, yb)
                loss_to_backprop = loss / float(accum_steps)
                scaler.scale(loss_to_backprop).backward()
                if ((batch_idx + 1) % accum_steps) == 0:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                batch_n = yb.size(0)
                total_loss += float(loss.item()) * batch_n
                preds = logits.argmax(dim=1)
                total_correct += int((preds == yb).sum())
                total_n += batch_n
        except torch.cuda.OutOfMemoryError as oom:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            raise RuntimeError("CUDA OOM during training batch") from oom

    stats = {"loss": total_loss / max(1, total_n), "accuracy": total_correct / max(1, total_n) if total_n>0 else 0.0}
    return stats


def validate_epoch_siamese(model: nn.Module, val_dl: DataLoader, loss_fn):
    model.eval()
    device = _device()
    val_loss = 0.0
    val_n = 0
    val_pos_acc = 0
    with torch.no_grad():
        try:
            num_batches = len(val_dl)
        except Exception:
            num_batches = None
        for batch in tqdm(val_dl, total=num_batches, desc="Validación (siamese)"):
            data = None
            labels = None
            try:
                data, labels = batch
            except Exception:
                data = batch
                labels = None

            if isinstance(data, (list, tuple)) and len(data) == 1 and isinstance(data[0], (list, tuple)):
                data = data[0]

            if isinstance(data, (list, tuple)) and len(data) == 3 and all(isinstance(x, torch.Tensor) for x in data):
                a, p, n = data
                a = a.to(device)
                p = p.to(device)
                n = n.to(device)
                emb_a = model(a)
                emb_p = model(p)
                emb_n = model(n)
                loss = loss_fn(emb_a, emb_p, emb_n)
                val_loss += float(loss.item()) * a.size(0)
                val_n += a.size(0)

            elif isinstance(data, (list, tuple)) and len(data) == 2 and all(isinstance(x, torch.Tensor) for x in data):
                a, b = data
                if labels is None:
                    # skip if no labels provided
                    continue
                a = a.to(device)
                b = b.to(device)
                labels = torch.tensor(labels, device=device) if not isinstance(labels, torch.Tensor) else labels.to(device)
                emb_a = model(a)
                emb_b = model(b)
                loss = contrastive_loss(emb_a, emb_b, labels, float(CONTRASTIVE_MARGIN))
                d = torch.norm(emb_a - emb_b, p=2, dim=1)
                preds = (d < float(CONTRASTIVE_MARGIN) / 2.0).long()
                val_pos_acc += int((preds == labels).sum())
                val_loss += float(loss.item()) * a.size(0)
                val_n += a.size(0)

            else:
                continue

    return (val_loss / max(1, val_n), val_pos_acc / max(1, val_n) if val_n>0 else 0.0)


def _compute_embeddings(model: nn.Module, dl: DataLoader):
    """Compute L2-normalized embeddings and labels for all images in a dataset DataLoader or dataset-like object."""
    model.eval()
    device = _device()
    embs = []
    labs = []
    # If dl is a DataLoader of pairs/triplets, prefer building a FileImageDataset over the underlying paths
    try:
        dataset = dl.dataset
        if hasattr(dataset, "X_paths") and hasattr(dataset, "y"):
            tmp_ds = FileImageDataset(dataset.X_paths, dataset.y, transform=getattr(dataset, "transform", None))
            tmp_dl = DataLoader(tmp_ds, batch_size=getattr(dl, "batch_size", 64), shuffle=False,
                                num_workers=0, pin_memory=False)
        else:
            tmp_dl = dl
    except Exception:
        tmp_dl = dl

    with torch.no_grad():
        for xb, yb in tmp_dl:
            xb = xb.to(device)
            emb = model(xb)
            # force CPU numpy
            emb = emb.detach().cpu().numpy()
            # L2 normalize
            norms = (emb ** 2).sum(axis=1, keepdims=True) ** 0.5
            norms[norms == 0] = 1.0
            emb = emb / norms
            embs.append(emb)
            labs.append(np.array(yb))

    if len(embs) == 0:
        return np.zeros((0, 0), dtype=np.float32), np.array([], dtype=np.int32)
    embs = np.concatenate(embs, axis=0)
    labs = np.concatenate(labs, axis=0)
    return embs.astype(np.float32), labs.astype(np.int32)


def _retrieval_metrics(embs: np.ndarray, labels: np.ndarray, ks=(1, 5, 10)):
    """Compute Recall@K and mAP for given L2-normalized embeddings and integer labels.
    Returns dict with recall@k and mAP.
    """
    import numpy as _np

    n = embs.shape[0]
    if n == 0:
        return {f"R@{k}": 0.0 for k in ks}, 0.0

    # similarity matrix (cosine since normalized) - higher is more similar
    sim = embs @ embs.T
    # exclude self by setting diagonal to very small
    _np.fill_diagonal(sim, -1e9)

    recalls = {}
    for k in ks:
        topk = _np.argpartition(-sim, kth=min(k, n-1)-1, axis=1)[:, :k]
        # for each query, check if any topk has same label
        hits = 0
        for i in range(n):
            gt = labels[i]
            candidates = topk[i]
            if any(labels[c] == gt for c in candidates):
                hits += 1
        recalls[f"R@{k}"] = hits / n

    # mAP
    ap_list = []
    for i in range(n):
        gt = labels[i]
        # relevance vector excluding self
        sims = sim[i]
        order = _np.argsort(-sims)
        rel = (labels[order] == gt).astype(_np.int32)
        # exclude self if present
        # compute number of relevant excluding self
        num_rel = int((_np.sum(labels == gt) - 1))
        if num_rel <= 0:
            ap_list.append(0.0)
            continue
        cum_rel = _np.cumsum(rel)
        precision_at_k = cum_rel / (_np.arange(1, len(rel) + 1))
        ap = (_np.sum(precision_at_k * rel) / num_rel)
        ap_list.append(ap)
    mAP = float(_np.mean(ap_list)) if len(ap_list) > 0 else 0.0

    return recalls, mAP


def contrastive_loss(a: torch.Tensor, b: torch.Tensor, label: torch.Tensor, margin: float):
    d = torch.norm(a - b, p=2, dim=1)
    pos = label.float() * 0.5 * torch.pow(d, 2)
    neg = (1 - label.float()) * 0.5 * torch.pow(torch.clamp(margin - d, min=0.0), 2)
    return (pos + neg).mean()


def train(model: nn.Module, train_dl: DataLoader, val_dl: DataLoader, test_dl: Optional[DataLoader] = None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = _device()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # optional LR scheduler
    scheduler = None
    if LR_SCHEDULER == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max' if SIAMESE else 'min',
                                                               factor=LR_FACTOR, patience=LR_PATIENCE,
                                                               min_lr=LR_MIN, verbose=True)
    if SIAMESE:
        if SIAMESE_LOSS == "triplet":
            loss_fn = nn.TripletMarginLoss(margin=float(TRIPLET_MARGIN), p=2)
        else:
            loss_fn = None
    else:
        loss_fn = nn.CrossEntropyLoss()
    accum_steps = GRADIENT_ACCUMULATION_STEPS if USE_GRADIENT_ACCUMULATION else 1
    scaler = GradScaler(enabled=(device.type == 'cuda'))

    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    # checkpoint metrics: for classifier monitor val_accuracy (best_val),
    # for siamese monitor mAP and R@1
    best_val = -1.0
    best_map = -1.0
    best_r1 = -1.0
    best_path = CHECKPOINT_PATH.replace('.keras', '.pth')

    patience_left = ES_PATIENCE if USE_EARLY_STOPPING else None

    # dynamic control file: create/ensure default before training
    dyn_path = os.path.join(os.getcwd(), "dynamic_input.json")
    try:
        with open(dyn_path, "w") as f:
            json.dump({"stop_training": False}, f)
    except Exception:
        print(f"Warning: could not create dynamic input file at {dyn_path}")

    for epoch in range(EPOCHS):
        # training epoch
        train_stats = train_epoch(model, train_dl, opt, loss_fn, scaler, accum_steps)
        train_loss, train_acc = train_stats.get("loss", 0.0), train_stats.get("accuracy", 0.0)

        # validation
        if SIAMESE:
            val_loss, val_acc = validate_epoch_siamese(model, val_dl, loss_fn)
            # compute retrieval metrics on val set
            val_embs, val_labels = _compute_embeddings(model, val_dl)
            recalls, mAP = _retrieval_metrics(val_embs, val_labels, ks=(1,5,10))
            r1 = recalls.get("R@1", 0.0)
            r5 = recalls.get("R@5", 0.0)
            r10 = recalls.get("R@10", 0.0)
            print(f"Epoch {epoch+1}/{EPOCHS} - loss={train_loss:.4f} acc=N/A val_loss={val_loss:.4f} val_acc={val_acc:.3f} R@1={r1:.3f} R@5={r5:.3f} R@10={r10:.3f} mAP={mAP:.3f}")
            # add retrieval metrics to history
            history.setdefault("val_recall@1", []).append(r1)
            history.setdefault("val_recall@5", []).append(r5)
            history.setdefault("val_recall@10", []).append(r10)
            history.setdefault("val_map", []).append(mAP)
            # step scheduler by R@1 (higher is better)
            if scheduler is not None:
                try:
                    scheduler.step(r1)
                except Exception:
                    # scheduler may expect a scalar; ignore failures
                    pass
        else:
            val_loss, val_acc = validate_epoch_logits(model, val_dl)
            print(f"Epoch {epoch+1}/{EPOCHS} - loss={train_loss:.4f} acc={train_acc:.3f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")
            if scheduler is not None:
                try:
                    # for logits/classifier, smaller val_loss is better
                    scheduler.step(val_loss)
                except Exception:
                    pass

        if device.type == 'cuda':
            try:
                max_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(f"  Peak VRAM this epoch: {max_alloc:.2f} GiB")
                torch.cuda.reset_peak_memory_stats(device)
            except Exception:
                pass

        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        # checkpoint: check for improvement first
        improved = False
        if USE_MODEL_CHECKPOINT:
            if SIAMESE:
                # use mAP and R@1 as improvement signals
                try:
                    current_map = float(mAP)
                except Exception:
                    current_map = -1.0
                try:
                    current_r1 = float(r1)
                except Exception:
                    current_r1 = -1.0
                if current_map > best_map or current_r1 > best_r1:
                    improved = True
                    best_map = max(best_map, current_map)
                    best_r1 = max(best_r1, current_r1)
            else:
                if val_acc > best_val:
                    improved = True
                    best_val = val_acc

            if improved:
                try:
                    torch.save(model.state_dict(), best_path)
                    print(f"  Guardado mejor modelo en {best_path}")
                except Exception as e:
                    print(f"Warning: failed to save checkpoint: {e}")

        # early stopping: reset patience when improved, else decrement
        if USE_EARLY_STOPPING:
            if improved:
                patience_left = ES_PATIENCE
            else:
                if patience_left is None:
                    patience_left = ES_PATIENCE
                patience_left -= 1
                if patience_left <= 0:
                    print("Early stopping activado.")
                    break

        # dynamic input check: allow external flag to stop after current epoch
        try:
            with open(dyn_path, "r") as f:
                dyn = json.load(f)
            if isinstance(dyn, dict) and dyn.get("stop_training"):
                print(f"dynamic_input.json requested stop (epoch {epoch+1}). Ending training after this epoch.")
                break
        except Exception:
            # ignore errors reading dynamic file
            pass

    # Confusion matrices each epoch handled separately in TF; here we provide a function below.
    # If siamese, optionally evaluate retrieval metrics on test set once training ends
    if SIAMESE and test_dl is not None:
        print("Calculando métricas de retrieval en TEST...")
        # compute embeddings for train/val/test (train_dl may be large; use train_dl if available)
        try:
            train_embs, train_labels = _compute_embeddings(model, train_dl)
        except Exception:
            train_embs, train_labels = np.zeros((0,0), dtype=np.float32), np.array([], dtype=np.int32)
        test_embs, test_labels = _compute_embeddings(model, test_dl)
        recalls, mAP = _retrieval_metrics(test_embs, test_labels, ks=(1,5,10))
        print("Test retrieval:", {**recalls, "mAP": mAP})
        history.setdefault("test_recall@1", []).append(recalls.get("R@1", 0.0))
        history.setdefault("test_recall@5", []).append(recalls.get("R@5", 0.0))
        history.setdefault("test_recall@10", []).append(recalls.get("R@10", 0.0))
        history.setdefault("test_map", []).append(mAP)

        # --- Confusion matrix via nearest-neighbor on train embeddings ---
        if train_embs.shape[0] > 0:
            # Ensure normalized embeddings (dot product = cosine)
            def nn_predict(train_embs, train_labels, query_embs):
                # train_embs: (N, D), query_embs: (M, D)
                sims = query_embs @ train_embs.T
                idx = np.argmax(sims, axis=1)
                return train_labels[idx]

            y_pred = nn_predict(train_embs, train_labels, test_embs)
            y_true = test_labels
            labels_range = list(range(int(max(y_true.max() if y_true.size else 0, y_pred.max() if y_pred.size else 0) + 1)))
            cm = confusion_matrix(y_true, y_pred, labels=labels_range)
            cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_siamese.png")
            cmn_path = os.path.join(OUTPUT_DIR, "confusion_matrix_siamese_normalized.png")
            with np.errstate(divide="ignore", invalid="ignore"):
                row_sums = cm.sum(axis=1, keepdims=True)
                cm_norm = cm.astype(np.float32) / np.where(row_sums == 0, 1, row_sums)
            class_names = getattr(test_dl, "class_names", None)
            _plot_confusion_matrix(cm, "Matriz de confusión (siamese NN)", cm_path, class_names)
            _plot_confusion_matrix(cm_norm, "Matriz de confusión normalizada (siamese NN)", cmn_path, class_names)
            print(f"Matriz de confusión siamese guardada en: {cm_path}")

            # Precision/Recall/F1 using NN predictions (macro/micro)
            prf = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
            # also compute macro and micro
            p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
            p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)
            print(f"Precision/Recall/F1 macro: P={p_macro:.4f} R={r_macro:.4f} F1={f1_macro:.4f}")
            print(f"Precision/Recall/F1 micro: P={p_micro:.4f} R={r_micro:.4f} F1={f1_micro:.4f}")

        # --- Distance histogram: intra vs inter class ---
        try:
            # sample up to 5000 points to compute pairwise distances
            N = min(5000, test_embs.shape[0])
            if N >= 2:
                idx = np.random.choice(test_embs.shape[0], N, replace=False)
                samp = test_embs[idx]
                labs = test_labels[idx]
                # compute pairwise distances efficiently
                dists = np.sqrt(((samp[:, None, :] - samp[None, :, :]) ** 2).sum(axis=2))
                intra = dists[labs[:, None] == labs[None, :]]
                inter = dists[labs[:, None] != labs[None, :]]
                # remove zeros on diagonal
                intra = intra[intra > 0]
                # plot histograms
                plt.figure(figsize=(8, 5))
                plt.hist(intra.flatten(), bins=80, alpha=0.6, label='intra-class')
                plt.hist(inter.flatten(), bins=80, alpha=0.6, label='inter-class')
                plt.legend()
                plt.title('Distribución de distancias intra vs inter-clase (test)')
                dpath = os.path.join(OUTPUT_DIR, 'distances_intra_inter_hist.png')
                plt.savefig(dpath, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"Histograma distancias guardado en: {dpath}")
        except Exception as e:
            print(f"Warning: failed to compute distance histogram: {e}")

        # --- ROC-AUC and PR-AUC over sampled pairs ---
        try:
            # sample up to 100k pairs
            max_pairs = 100000
            n = test_embs.shape[0]
            if n >= 2:
                # generate random pairs
                m = min(max_pairs, n * (n - 1) // 2)
                # sample pairs by random indices
                i_idx = np.random.randint(0, n, size=m)
                j_idx = np.random.randint(0, n, size=m)
                mask = i_idx != j_idx
                i_idx = i_idx[mask]
                j_idx = j_idx[mask]
                sims = (test_embs[i_idx] * test_embs[j_idx]).sum(axis=1)
                pair_labels = (test_labels[i_idx] == test_labels[j_idx]).astype(int)
                if len(np.unique(pair_labels)) > 1:
                    roc = roc_auc_score(pair_labels, sims)
                    ap = average_precision_score(pair_labels, sims)
                else:
                    roc = float('nan')
                    ap = float('nan')
                print(f"ROC-AUC (pairs sample): {roc:.4f}  PR-AUC (AP): {ap:.4f}")
                # save a simple PR curve
                try:
                    from sklearn.metrics import precision_recall_curve
                    prec, rec, _ = precision_recall_curve(pair_labels, sims)
                    plt.figure(figsize=(6, 6))
                    plt.plot(rec, prec)
                    plt.xlabel('Recall')
                    plt.ylabel('Precision')
                    plt.title('Precision-Recall curve (pairs sample)')
                    prpath = os.path.join(OUTPUT_DIR, 'pr_curve_pairs.png')
                    plt.savefig(prpath, dpi=150, bbox_inches='tight')
                    plt.close()
                except Exception:
                    pass
        except Exception as e:
            print(f"Warning: failed to compute ROC/PR AUC over pairs: {e}")

        # --- Retrieval plots: R@k and mAP over epochs if available ---
        try:
            # R@1/5/10
            plt.figure(figsize=(8, 5))
            plt.plot(history.get('val_recall@1', []), label='Val R@1')
            plt.plot(history.get('val_recall@5', []), label='Val R@5')
            plt.plot(history.get('val_recall@10', []), label='Val R@10')
            plt.title('Recall@K (validación)')
            plt.xlabel('Épocas')
            plt.ylabel('Recall')
            plt.legend()
            rpath = os.path.join(OUTPUT_DIR, 'recall_at_k.png')
            plt.savefig(rpath, dpi=150, bbox_inches='tight')
            plt.close()

            plt.figure(figsize=(8, 5))
            plt.plot(history.get('val_map', []), label='Val mAP')
            plt.title('mAP (validación)')
            plt.xlabel('Épocas')
            plt.ylabel('mAP')
            plt.legend()
            mappath = os.path.join(OUTPUT_DIR, 'map_validation.png')
            plt.savefig(mappath, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved retrieval plots: {rpath}, {mappath}")
        except Exception as e:
            print(f"Warning: failed to save retrieval plots: {e}")

    return history


def evaluate(model: nn.Module, test_dl: DataLoader):
    return _evaluate_logits(model, test_dl)


def plot_history(history):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.plot(history.get("accuracy", []), label="Entrenamiento")
    plt.plot(history.get("val_accuracy", []), label="Validación")
    plt.title("Precisión")
    plt.xlabel("Épocas")
    plt.ylabel("Accuracy")
    plt.legend()
    acc_path = os.path.join(OUTPUT_DIR, "training_accuracy.png")
    plt.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Gráfico de precisión guardado en: {acc_path}")

    if "loss" in history or "val_loss" in history:
        plt.figure(figsize=(8, 5))
        plt.plot(history.get("loss", []), label="Entrenamiento")
        plt.plot(history.get("val_loss", []), label="Validación")
        plt.title("Pérdida")
        plt.xlabel("Épocas")
        plt.ylabel("Loss")
        plt.legend()
        loss_path = os.path.join(OUTPUT_DIR, "training_loss.png")
        plt.savefig(loss_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Gráfico de pérdida guardado en: {loss_path}")


def _plot_confusion_matrix(cm: np.ndarray, title: str, out_path: str, class_names=None):
    import matplotlib.pyplot as plt
    num_classes = cm.shape[0]
    # Dynamic figure size based on number of classes (no upper cap)
    side = max(CM_MIN_FIGSIZE, num_classes * CM_CELL_SIZE_INCH)
    plt.figure(figsize=(side, side))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    tick_font = 8 if num_classes > 50 else 10 if num_classes > 30 else 12
    if class_names is not None and len(class_names) == num_classes:
        plt.xticks(tick_marks, class_names, rotation=45, ha="right", fontsize=tick_font)
        plt.yticks(tick_marks, class_names, fontsize=tick_font)
    else:
        plt.xticks(tick_marks, tick_marks, rotation=45, fontsize=tick_font)
        plt.yticks(tick_marks, tick_marks, fontsize=tick_font)
    plt.ylabel("Verdadero")
    plt.xlabel("Predicho")

    # Annotate all cells (image can be large)
    thresh = cm.max() / 2.0 if cm.size > 0 else 0.5
    cell_font = 8 if num_classes > 50 else 10 if num_classes > 30 else 12
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if isinstance(val, float):
                txt = f"{val:.2f}" if cm.max() <= 1.0 else f"{val:.0f}"
            else:
                txt = str(val)
            plt.text(j, i, txt,
                     ha="center", va="center",
                     color="white" if val > thresh else "black",
                     fontsize=cell_font)

    # Light grid to delineate cells
    ax = plt.gca()
    ax.set_xticks(np.arange(-0.5, num_classes, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_classes, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=CM_DPI, bbox_inches="tight")
    plt.close()


def confusion_matrices(model: nn.Module, dl: DataLoader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in dl:
            logits = model(xb.to(_device()))
            preds = logits.argmax(dim=1).cpu().numpy()
            y_true.extend(yb.numpy())
            y_pred.extend(preds)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    labels = list(range(int(max(y_true.max(), y_pred.max()) + 1)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = cm.astype(np.float32) / np.where(row_sums == 0, 1, row_sums)
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    cmn_path = os.path.join(OUTPUT_DIR, "confusion_matrix_normalized.png")
    class_names = getattr(dl, "class_names", None)
    _plot_confusion_matrix(cm, "Matriz de confusión", cm_path, class_names)
    _plot_confusion_matrix(cm_norm, "Matriz de confusión (normalizada)", cmn_path, class_names)
    print(f"Matriz de confusión guardada en: {cm_path}")
    print(f"Matriz de confusión normalizada guardada en: {cmn_path}")
    return cm, cm_norm, cm_path, cmn_path