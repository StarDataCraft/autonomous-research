"""Measure strict readiness and full processing on the same cached image batch."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import json
import sentinel
from rapid import names, cache


def replay(record):
    seed = list(json.loads(record.read_text())['inputs'])
    files = names(seed[0][:8],'c3')
    i = files.index(seed[0])
    files = files[i-2:i] + seed
    with TemporaryDirectory() as root:
        paths = cache(Path(root),files)
        observed = sentinel.time(paths[-1]).replace(tzinfo=timezone.utc)
        with patch.object(sentinel,'latest',return_value=files), \
             patch.object(sentinel,'cache',return_value=paths), \
             patch.object(sentinel,'datetime',wraps=datetime) as clock:
            clock.now.return_value = observed
            start = perf_counter()
            primary = sentinel.poll(priority=True)
            middle = perf_counter()
            full = sentinel.poll()
            end = perf_counter()
        assert primary['12'] == full['12'] and primary.get('priority_alert')
        return dict(files=[p.name for p in paths], strict=primary['12'],
                    priority_s=round(middle-start,2), full_s=round(end-middle,2))


if __name__ == '__main__':
    import sys
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
