"""Render film.html to video. Usage: render.py zh|en OUT.mp4   or   render.py sheet zh|en OUT.jpg T T T ..."""
import asyncio, base64, io, os, subprocess, sys
from pathlib import Path
from playwright.async_api import async_playwright

FPS, DUR, PAGE = 30, 80, Path(__file__).with_name("film.html").resolve().as_uri()

async def page(p):
    b = await p.chromium.launch(executable_path=os.environ.get("CHROME")); pg = await b.new_page(viewport=dict(width=1920, height=1080))
    pg.on("pageerror", lambda e: print("page error:", e)); await pg.goto(PAGE)
    await pg.evaluate("document.fonts.ready"); return b, pg

GRAB = "([ts,l])=>ts.map(t=>{draw(t,l);return cv.toDataURL('image/jpeg',.92).slice(23)})"

async def sheet(lang, out, ts):
    from PIL import Image
    async with async_playwright() as p:
        b, pg = await page(p); im = [Image.open(io.BytesIO(base64.b64decode(x))).resize((640, 360)) for x in await pg.evaluate(GRAB, [ts, lang])]
        s = Image.new("RGB", (640 * 3, 360 * -(-len(im) // 3)))
        for i, x in enumerate(im): s.paste(x, (i % 3 * 640, i // 3 * 360))
        s.save(out); await b.close()

async def video(lang, out):
    tmp = out + ".part.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", str(FPS), "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                           "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-tune", "animation", tmp], stdin=subprocess.PIPE)
    async with async_playwright() as p:
        b, pg = await page(p)
        for i in range(0, FPS * DUR, 15):
            for x in await pg.evaluate(GRAB, [[j / FPS for j in range(i, i + 15)], lang]): ff.stdin.write(base64.b64decode(x))
        await b.close()
    ff.stdin.close()
    if ff.wait(): sys.exit("ffmpeg failed")
    os.replace(tmp, out)

if __name__ == "__main__":
    a = sys.argv[1:]
    asyncio.run(sheet(a[1], a[2], [float(x) for x in a[3:]]) if a[0] == "sheet" else video(*a))
