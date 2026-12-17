"""Produce a local contact sheet for the top track. No label file required."""
import io
import sys
import json
import zipfile
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw


def review(archive, records):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    record = next(r for r in records if r["sha256"] == digest)
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".gif"))
        sheet = Image.new("RGB", (900, 200*((len(names)+4)//5)), "#10182a")
        pen = ImageDraw.Draw(sheet)
        for i, (name, pos, time) in enumerate(zip(
                names, record["top_xy"], record["times"], strict=True)):
            x, y = map(round, pos)
            left, top = i % 5 * 180, i // 5 * 200
            frame = Image.open(io.BytesIO(z.read(name))).convert("L")
            crop = frame.crop((x-28, y-28, x+29, y+29)).resize((171, 171), 0)
            sheet.paste(crop, (left, top))
            pen.ellipse((left+68, top+68, left+102, top+102), outline="cyan")
            pen.text((left+4, top+175), f"{time[5:16]}   {x},{y}", fill="white")
    return sheet


if __name__ == "__main__":
    records = map(json.loads, Path(sys.argv[2]).read_text().splitlines())
    review(Path(sys.argv[1]), records).save(sys.argv[3])
