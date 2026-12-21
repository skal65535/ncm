import torch


def prefix_pad_bias(prefix_pad_mask, total_len, dtype, device):
    B, P = prefix_pad_mask.shape
    # Leave one attention key visible for an entirely padded prefix.
    safe_mask = prefix_pad_mask.clone()
    all_pad = safe_mask.all(dim=1)
    if all_pad.any():
        safe_mask[all_pad, 0] = False
    bias = torch.zeros(B, 1, 1, total_len, dtype=dtype, device=device)
    bias[:, :, :, :P] = torch.where(
        safe_mask[:, None, None, :],
        torch.tensor(float("-inf"), dtype=dtype, device=device),
        torch.tensor(0.0, dtype=dtype, device=device),
    )
    return bias
