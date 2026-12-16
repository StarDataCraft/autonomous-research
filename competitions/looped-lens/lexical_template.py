"""Use each vocabulary class at most once, preserving the leading token's score order."""
import base64
import struct
import zlib

# The builder inserts integer vocabulary metadata, without prompts or trained weights.
PACKED = b''
_CLASSES = None


def classes():
    global _CLASSES
    if _CLASSES is None:
        raw = zlib.decompress(base64.b64decode(PACKED, validate=True))
        _CLASSES = struct.unpack('<200058i', raw)
    return _CLASSES


def choose(ranking, table):
    seen = {-1}
    selected = []
    for token in ranking:
        key = table[token]
        if key not in seen:
            selected.append(token)
            seen.add(key)
            if len(selected) == 10:
                break
    return selected


def select(scores):
    """Preserve torch.topk(10) ties. A larger k can change their order."""
    table = classes()
    initial = scores.topk(10).indices.tolist()
    out = choose(initial, table)
    if len(out) < 10:
        out = choose(initial + scores.topk(128).indices.tolist(), table)
    if len(out) < 10:
        out = choose(initial + scores.argsort(descending=True).tolist(), table)
    return out


def readout(model, h, block_states, layer):
    normalized = model.model.language_model.norm(h)
    return select(model.lm_head(normalized).float())
