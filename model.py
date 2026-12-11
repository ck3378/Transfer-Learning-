"""Backbones and the dual-head model.  Owner: Alex.

All three backbones are ViT-B and output a 768-dim feature z, so the heads are identical:
    sup ViT-B/16   timm  "vit_base_patch16_224"
    DINOv2 B/14    torch.hub "facebookresearch/dinov2", "dinov2_vitb14"
    CLIP B/16      open_clip, 768-dim features BEFORE the projection layer
"""

BACKBONES = ("supervised", "dinov2", "clip")
FEAT_DIM = 768


def load_backbone(name: str):
    """Return an nn.Module mapping images (B,3,224,224) -> z (B,768)."""
    raise NotImplementedError


class DualHeadModel:  # nn.Module
    """z -> (super_logits (B,3), sub_logits (B,87)). forward also returns z for novelty scores."""


def set_backbone_trainable(model, trainable: bool):
    raise NotImplementedError
