import torch
from omegaconf import OmegaConf

from models.vqvae import VQVAE


def load_stage1_checkpoint(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = VQVAE(
        **ckpt["common"],
        vqvae_vocab_size=ckpt["vqvae_vocab_size"],
        vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
    )
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    bad = [k for k in missing + unexpected if not k.endswith("ema_usage")]
    assert not bad, f"Unexpected state_dict mismatch: {bad}"
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt
