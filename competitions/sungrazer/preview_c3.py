"""Make a private watchlist once eight consecutive exposures exist."""

from annulus import predict_pair, Path, json, sys, time
from rapid import segments


def preview(folder, out):
    paths = sorted(folder.glob("*_c3_1024.jpg"))
    if not paths:
        return dict(status="empty")
    recent = [Path(n) for n in segments([str(f) for f in paths])[-1]]
    if len(recent) < 8:
        return dict(status="waiting", available=len(recent))
    files = recent[-8:]
    tracks = predict_pair(files)["dual"]
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (files[-1].stem + "-preview.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(files=[f.name for f in files], tracks=tracks)))
    tmp.replace(dest)
    return dict(status="private", count=len(tracks), end=time(files[-1]).isoformat())


if __name__ == "__main__":
    print(preview(Path(sys.argv[1]), Path(sys.argv[2])))
