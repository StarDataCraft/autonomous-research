"""Fixed lexical-first interleaving. No weights, labels or prompt-dependent switches."""
def merge(original,corrected,table):
    seen = {-1}
    result = []
    for pair in zip(original,corrected,strict=True):
        for token in pair:
            group = table[token]
            if group not in seen:
                result.append(token)
                seen.add(group)
                if len(result)==10:
                    return result
    raise ValueError('Expected two lexical rankings of ten distinct classes')
