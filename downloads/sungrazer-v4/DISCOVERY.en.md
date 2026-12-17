# Dual-camera review and faint-object detection

The December 15 C3 candidate matches all three shared positions in [the existing report](https://sungrazer.nrl.navy.mil/index.php/report/reportwb20261215030606) within 5 pixels. Its median offset is 2.016 pixels. The C2 path starts 1.9 hours later. Historical and solar-overlay calibrations give 2.69 and 3.25 C3 pixels of separation. Velocity differs by 1.07 C3 pixels per hour. Three of seven intermediate images support interpolation, ranking second among 334 paths. Treat this as a possible duplicate. Neither calibration establishes orbital identity.

## Validation

Of 102 catalog IDs, five lacked coordinate files. We fitted a shared scale and two offsets using 22 closely timed pairs from 2008. A match requires position error at most 8 pixels and velocity discrepancy at most 4 pixels per hour. In 2009, 40 of 44 true pairs and 41 of 1,892 deliberately mismatched pairs passed. Catalog comparisons choose the better offset. Live comparisons use the solar outline. Decoys share tracks and cannot estimate the probability that a given match is wrong.

The faint search caps peak brightness contributions and accumulates evidence along three acceleration hypotheses. Median errors for the four unseen frames follow.

|Target|Curve, px|Faint, px|
|---|---:|---:|
|1786|1.22|4.65|
|1787|1.07|219.20|
|1793|43.28|2.45|
|1795|621.15|2.06|
|1798|522.27|2.04|
|1799|725.54|86.98|

The respective top tracks hit 2/6 and 4/6. Retaining both gave at least one hit in 5/6. None of the six faint-search winners passed the original image gate. In four backgrounds, simulated point sources at amplitudes 8, 16 and 32 yielded 6, 12 and 12 recoveries in 12 trials per level. No zero-amplitude control matched. These are grayscale values, not magnitudes.

For SOHO-1793, the bright competing track is consistent with C/2010 B3. Against [MPEC R75](https://www.minorplanetcenter.net/mpec/K10/K10R75.html) and [R77](https://www.minorplanetcenter.net/mpec/K10/K10R77.html), 18 relative separations differed by a median 0.33 pixels at 56 arcseconds per pixel. This does not establish absolute astrometry.

A subsequent scan added 67 new frames to the 445-image snapshot. One remaining candidate failed a ten-frame follow-up. The [recent report feed](https://sungrazer.nrl.navy.mil/plain-text-reports) changes and does not cover every report. No new discovery was claimed. The tools do not submit reports.

## Reproduction

Run in this directory with Python 3.12. Network downloads and the current reporting feed may differ from the archived snapshot.
~~~sh
python -m pip install -r requirements.txt
python -m unittest
D=/tmp/lasco-review
python dual.py "$D/archive"
python external.py "$D/archive"
python sensitivity.py "$D/archive"
python mpc_check.py "$D/archive"
python replay_day.py "$D/sky"
python inject.py "$D/sky"
python forward.py "$D/sky" "$D/short"
python point.py "$D/sky" "$D/curve" --refine
python faint.py "$D/sky" "$D/dim"
python shortlist.py "$D/sky" "$D/short" "$D/curve" "$D/dim"
python casebook.py "$D/sky" "$D/short/20261215_1624_c2_1024.json" 1 "$D/dim/20261215_1218_c3_1024.json" 1 "$D/dual.html"
~~~
