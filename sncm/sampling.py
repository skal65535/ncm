import torch
import torch.nn.functional as F


def sample_logits(logits, temperature=0.0, top_p=0.9, generator=None):
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = cum - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        flat_p = probs.reshape(-1, probs.shape[-1])
        sampled_sorted = torch.multinomial(flat_p, 1, generator=generator).view(
            *probs.shape[:-1], 1
        )
        return sorted_idx.gather(-1, sampled_sorted).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    flat_p = probs.reshape(-1, probs.shape[-1])
    return torch.multinomial(flat_p, 1, generator=generator).view(*probs.shape[:-1])
