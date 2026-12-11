"""Training loops: LP, FT, LP-FT.  Owner: Alex.

Loss: L = CE_super + lambda * CE_sub.  Mixed precision; checkpoint every epoch to Drive; resume if a checkpoint exists.
"""


def train(model, loaders, strategy: str, cfg: dict, ckpt_dir: str):
    """strategy in {"lp", "ft", "lpft"}. Returns the trained model and a history dict."""
    raise NotImplementedError
