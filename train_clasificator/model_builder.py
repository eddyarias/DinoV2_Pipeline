from typing import Tuple
import os
import torch
import torch.nn as nn
import torchvision.models as tvm
import warnings

from train_clasificator.config import (
    BASE_MODEL, BASE_TRAINABLE, SPATIAL_DROPOUT,
    DENSE1_UNITS, DENSE1_DROPOUT, DENSE2_UNITS, DENSE2_DROPOUT,
    DINO_MODEL_NAME, DINO_IMAGE_SIZE,
    SIAMESE, SIAMESE_EMBED_DIM,
    EMBEDDING_NORMALIZE,
)

def _get_backbone() -> Tuple[nn.Module, int]:
    """Devuelve (backbone, out_dim). Incluye soporte para DINOv2."""
    print("Construyendo backbone:", BASE_MODEL)
    name = BASE_MODEL.lower()
    if name == "dinov2":
        m = torch.hub.load('facebookresearch/dinov2', DINO_MODEL_NAME)
        m.eval()
        for p in m.parameters():
            p.requires_grad = bool(BASE_TRAINABLE)
            
        out_dim = None
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dummy = torch.zeros(1, 3, int(DINO_IMAGE_SIZE), int(DINO_IMAGE_SIZE), device=device)
            # move model to device for the probe
            m = m.to(device)
            with torch.no_grad():
                out = m(dummy)
            if out.ndim == 4:
                out_dim = int(out.shape[1])
            elif out.ndim == 3:
                out_dim = int(out.shape[-1])
            else:
                out_dim = int(out.shape[-1])
        except Exception as e:
            # Common failure: xformers.memory_efficient_attention not supported on CPU.
            warnings.warn(f"Could not run a forward pass on DINOv2 backbone to infer output dim: {e}")
            # Try several heuristic attributes that may hold the embedding dimension
            for attr in ("embed_dim", "embed_dims", "num_features", "feature_dim", "dim", "embed_size"):
                if hasattr(m, attr):
                    try:
                        out_dim = int(getattr(m, attr))
                        break
                    except Exception:
                        pass

            # Inspect Linear modules as a last resort (take first Linear.in_features)
            if out_dim is None:
                try:
                    for _, module in m.named_modules():
                        if isinstance(module, nn.Linear):
                            out_dim = int(module.in_features)
                            break
                except Exception:
                    out_dim = None

            if out_dim is None:
                raise RuntimeError(
                    "Unable to infer DINOv2 backbone output dimension automatically. "
                    "Run on a machine with CUDA available or install xformers with CUDA support, "
                    "or change BASE_MODEL to a non-DINOv2 backbone."
                ) from e

        return m, out_dim
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        out_dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "efficientnetb0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        out_dim = m.classifier[-1].in_features
        m.classifier[-1] = nn.Identity()
    elif name == "densenet121":
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.DEFAULT)
        out_dim = m.classifier.in_features
        m.classifier = nn.Identity()
    elif name == "mobilenetv2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.DEFAULT)
        out_dim = m.classifier[-1].in_features
        m.classifier[-1] = nn.Identity()
    elif name == "inceptionv3":
        m = tvm.inception_v3(weights=tvm.Inception_V3_Weights.DEFAULT, aux_logits=False)
        out_dim = m.fc.in_features
        m.fc = nn.Identity()
    else:
        print("Advertencia: BASE_MODEL no reconocido, usando ResNet50 por defecto.")
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
        out_dim = m.fc.in_features
        m.fc = nn.Identity()
    for p in m.parameters():
        p.requires_grad = bool(BASE_TRAINABLE)
    return m, out_dim


class TopHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=float(SPATIAL_DROPOUT)),
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, DENSE1_UNITS),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(DENSE1_UNITS),
            nn.Dropout(p=float(DENSE1_DROPOUT)),
            nn.Linear(DENSE1_UNITS, DENSE2_UNITS),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(DENSE2_UNITS),
            nn.Dropout(p=float(DENSE2_DROPOUT)),
            nn.Linear(DENSE2_UNITS, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class TorchClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int, out_dim: int):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = TopHead(out_dim, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        if feats.ndim == 4:
            feats = self.pool(feats).flatten(1)
        elif feats.ndim == 3:
            feats = feats.mean(dim=1)
        return self.head(feats)


class EmbeddingHead(nn.Module):
    """Produce embeddings de tamaño fijo para aprendizaje métrico"""
    def __init__(self, in_dim: int, emb_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=float(SPATIAL_DROPOUT)),
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, DENSE1_UNITS),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(DENSE1_UNITS),
            nn.Dropout(p=float(DENSE1_DROPOUT)),
            nn.Linear(DENSE1_UNITS, emb_dim),
        )

    def forward(self, x):
        return self.net(x)


class SiameseModel(nn.Module):
    """Backbone + embedding head returning L2-normalized embeddings"""
    def __init__(self, backbone: nn.Module, emb_dim: int, out_dim: int):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = EmbeddingHead(out_dim, emb_dim)

    def forward(self, x):
        feats = self.backbone(x)
        if feats.ndim == 4:
            feats = self.pool(feats).flatten(1)
        elif feats.ndim == 3:
            feats = feats.mean(dim=1)
        emb = self.head(feats)
        if EMBEDDING_NORMALIZE:
            emb = nn.functional.normalize(emb, p=2, dim=1)
        return emb


def build_model(num_classes: int) -> nn.Module:
    backbone, out_dim = _get_backbone()
    if SIAMESE:
        return SiameseModel(backbone, SIAMESE_EMBED_DIM, out_dim)
    return TorchClassifier(backbone, num_classes, out_dim)


def load_checkpoint_into_model(model: nn.Module, ckpt_path: str, device: torch.device = None):
    """Load checkpoint into model. Supports raw state_dict or dict with 'model_state_dict'.
    Loads to CPU first (safe) and then moves model to device if provided.
    """
    sd = torch.load(ckpt_path, map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        state = sd["model_state_dict"]
    else:
        state = sd
    model.load_state_dict(state)
    if device is not None:
        model.to(device)
    return model