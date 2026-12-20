"""Secondary review only. Never refit on the seven verification frames."""
from forward import controls


def recover(first, last, joint, support):
    if not first or not last or not joint or sum(support) < 2:
        return False
    return (first['hits'] >= 2 and last['hits'] >= 2
            and joint['hits'] >= 5 and joint['rank'] == 1
            and max(c['rank']/c['count'] for c in (first,last)) <= .05)


def classify(maps, q, support):
    a, b = controls(maps[:3], q[:3]), controls(maps[3:], q[3:])
    strict = bool(a and b and a['review'] and b['review'] and all(support))
    return strict, strict or recover(a,b,controls(maps,q),support)
