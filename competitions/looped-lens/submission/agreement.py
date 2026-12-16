"""Read out one visit, with bounded support from that visit's saved blocks."""
import torch


def direction(h, block_states):
    # Skip the embedding row. Never look at another visit or token position.
    if block_states.shape[0] < 2:
        return h
    x = h.float()
    norm = x.norm()
    unit = x / norm.clamp_min(1e-12)
    history = torch.nn.functional.normalize(block_states[1:].float(), dim=-1)
    similarity = (history * unit).sum(-1, keepdim=True).clamp(0, 1)
    # Cap total auxiliary weight at 0.5 and diminish it when alignment is weak.
    support = (history * similarity).mean(dim=0)
    return (x + 0.5 * norm * support).to(h.dtype)


def readout(model, h, block_states, layer):
    state = direction(h, block_states)
    normalized = model.model.language_model.norm(state)
    return model.lm_head(normalized).float().topk(10).indices
