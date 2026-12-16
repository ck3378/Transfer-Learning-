"""Backbones (behind a registry) and the dual-head classifier.

To add a backbone: write a loader returning (module, spec) and add it to BACKBONES. Nothing else changes.
Every backbone maps (B, 3, size, size) images -> z of shape (B, 768).
"""
import torch
import torch.nn as nn

from data import N_SUB, N_SUPER

FEAT_DIM = 768
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _load_clip():
    """CLIP ViT-B/16 (OpenAI weights). Image tower only, with the final projection removed.

    CLIP's image tower ends in a linear projection 768 -> 512 into the shared image-text space.
    Setting proj=None returns the 768-dim pooled feature before it, so all three backbones share z in R^768.
    """
    import open_clip
    # "-quickgelu": OpenAI's weights were trained with the QuickGELU activation; the plain "ViT-B-16" config
    # uses standard GELU, which silently produces slightly wrong features with these weights.
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai")
    visual = clip_model.visual
    visual.proj = None
    mean, std = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD
    return visual, {"size": 224, "mean": tuple(mean), "std": tuple(std)}


def _load_dinov2():
    """DINOv2 ViT-B/14 (self-supervised). forward() returns the 768-dim CLS token. 224 = 16 patches of 14px."""
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    return net, {"size": 224, "mean": IMAGENET_MEAN, "std": IMAGENET_STD}


def _load_supervised():
    """Supervised ViT-B/16 (timm). num_classes=0 swaps the ImageNet classifier for identity -> pooled 768-dim z."""
    import timm
    net = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(net)  # this checkpoint's own mean/std (not always ImageNet's)
    return net, {"size": cfg["input_size"][-1], "mean": tuple(cfg["mean"]), "std": tuple(cfg["std"])}


class ScratchCNN(nn.Module):
    """Small CNN trained from scratch: the "no transfer" reference (build-up step 0). Four stages of
    [conv3x3 -> BatchNorm -> ReLU] x 2 + 2x2 max-pool take 64x64 images to a 4x4 map; global average pooling
    gives z in R^768, the same size as the ViT features, so the heads and all evaluation code are shared."""

    def __init__(self, widths=(64, 128, 256, FEAT_DIM)):
        super().__init__()
        layers, c_in = [], 3
        for c in widths:
            for _ in range(2):
                layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                c_in = c
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        return self.features(x).mean((2, 3))


def _load_scratch():
    """Randomly initialized CNN (no pretraining). Seeded so every call returns the same initial weights: the LP
    run (random features), the FT run (training from scratch) and WiSE-FT all need the same theta_0."""
    state = torch.random.get_rng_state()
    torch.manual_seed(0)
    net = ScratchCNN()
    torch.random.set_rng_state(state)
    return net, {"size": 64, "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)}


BACKBONES = {"clip": _load_clip, "dinov2": _load_dinov2, "supervised": _load_supervised, "scratch": _load_scratch}


def load_backbone(name: str):
    """Return (backbone_module, spec) where spec = {"size", "mean", "std"} for data.get_transform()."""
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {list(BACKBONES)}")
    net, spec = BACKBONES[name]()
    return net.eval(), spec


class Heads(nn.Module):
    """Two linear heads on a shared feature z: superclass (3 known) and subclass (87 known).

    Features are standardized with the training-set mean/std first. Backbones output features on very different
    scales, and without this, one learning rate would be too big for some backbones and too small for others.
    mu/sigma are buffers: saved in the state_dict and moved by .to(device), but never trained.
    """

    def __init__(self, feat_dim=FEAT_DIM):
        super().__init__()
        self.register_buffer("mu", torch.zeros(feat_dim))
        self.register_buffer("sigma", torch.ones(feat_dim))
        self.sup = nn.Linear(feat_dim, N_SUPER)
        self.sub = nn.Linear(feat_dim, N_SUB)

    def set_standardization(self, z_train):
        self.mu.copy_(z_train.mean(0))
        self.sigma.copy_(z_train.std(0).clamp_min(1e-6))

    def forward(self, z):
        z = (z - self.mu) / self.sigma
        return self.sup(z), self.sub(z)


class DualHeadModel(nn.Module):
    """Full model: image -> backbone -> z -> heads. Used once fine-tuning (FT / LP-FT) is added."""

    def __init__(self, backbone, heads):
        super().__init__()
        self.backbone, self.heads = backbone, heads

    def forward(self, x):
        z = self.backbone(x)
        super_logits, sub_logits = self.heads(z)
        return super_logits, sub_logits, z


def set_backbone_trainable(model: DualHeadModel, trainable: bool):
    for p in model.backbone.parameters():
        p.requires_grad = trainable
