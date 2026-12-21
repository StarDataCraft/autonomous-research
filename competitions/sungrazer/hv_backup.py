"""Independent C3 review using Helioviewer JP2 only. No Telegram routing."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import json
import re
from PIL import Image

from sentinel import screen
from longer import candidates

BASE = 'https://api.helioviewer.org/v2/'


def fetch(method, stamp):
    url = f'{BASE}{method}/?date={stamp:%Y-%m-%dT%H:%M:%SZ}&sourceId=5'
    with urlopen(url, timeout=15) as response:
        return response.read(5000000)


def closest(stamp):
    data = json.loads(fetch('getClosestImage',stamp))
    if data['name'] != 'LASCO C3':
        raise ValueError('unexpected camera')
    return datetime.fromisoformat(data['date']).replace(tzinfo=timezone.utc)


def image(stamp):
    data = fetch('getJP2Image',stamp)
    header = data[:12000]
    if b'<DETECTOR>C3</DETECTOR>' not in header:
        raise ValueError('camera')
    day = re.search(rb'<DATE_OBS>([^<]+)',header)
    clock = re.search(rb'<TIME_OBS>([^<]+)',header)
    if not day or not clock:
        raise ValueError('missing observation date')
    actual = datetime.strptime((day[1]+b' '+clock[1]).decode()[:19],
                               '%Y/%m/%d %H:%M:%S').replace(tzinfo=timezone.utc)
    if abs((actual-stamp).total_seconds()) > 2:
        raise ValueError('timestamp mismatch')
    with Image.open(BytesIO(data)) as frame:
        if frame.format != 'JPEG2000' or frame.size != (1024,1024):
            raise ValueError('unexpected image')
        frame.load()
    stream = BytesIO(data)
    stream.name = actual.strftime('%Y%m%d_%H%M_c3.jp2')
    return stream


def review(now):
    end = closest(now)
    age = (now-end).total_seconds()/60
    if not 0 <= age <= 180:
        return dict(status='stale',age_min=int(age))
    with ThreadPoolExecutor(3) as pool:
        times = sorted(set(pool.map(closest,[end-timedelta(minutes=12*i) for i in range(16)])))
        times = [t for t in times if t <= now][-12:]
        if len(times)<12 or any((b-a).total_seconds()>3600 for a,b in zip(times,times[1:])):
            return dict(status='gap',frames=len(times))
        frames = list(pool.map(image,times))
    secondary = []
    strict = screen(frames,secondary)
    return dict(status='review',source='Helioviewer C3',frames=len(frames),
                latest=times[-1].isoformat(),strict=strict,secondary=len(secondary),
                longer=len(candidates(frames)))


if __name__=='__main__':
    print(json.dumps(review(datetime.now(timezone.utc))))
