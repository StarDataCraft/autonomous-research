"""Conservative stellar comparison on the same twelve C3 frames."""
from star_check import compare


def classify(paths, xy):
    try:
        stats = compare(paths, xy, 4)
    except ValueError:
        return 'unknown'
    star = stats['star']
    track = stats['forecast']
    if star['hits'] >= 11 and star['mean_px'] <= 0.8 and (
            star['hits'] >= track['hits'] + 2 or
            (track['mean_px'] is not None and star['hits'] >= track['hits']
             and star['mean_px'] + 0.3 <= track['mean_px'])):
        # Two 2.5 px search radii plus endpoint pixel rounding.
        if stats['displacement_error'] > 5 + 2**0.5:
            return 'overlap'
        return 'stellar'
    if track['hits'] >= 9 and track['hits'] >= star['hits'] + 4:
        return 'moving'
    return 'ambiguous'
