"""Synthesise the film's sound from the same event times as film.html. Usage: sound.py OUT.wav"""
import sys, wave
import numpy as np

SR, DUR = 44100, 80
mix = np.zeros((SR * DUR, 2)); wet = np.zeros_like(mix); rng = np.random.default_rng(1)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)

def put(t, x, gain=1.0, pan=0.0, rev=.25):
    i = int(t * SR); x = x[: len(mix) - i]; st = np.stack([x * np.sqrt((1 - pan) / 2), x * np.sqrt((1 + pan) / 2)], 1) * gain
    mix[i:i + len(x)] += st; wet[i:i + len(x)] += st * rev

def T(d): return np.arange(int(d * SR)) / SR
def noise(d): return rng.standard_normal(int(d * SR))
def lowpass(x, f):
    X = np.fft.rfft(x); q = np.fft.rfftfreq(len(x), 1 / SR); return np.fft.irfft(X / (1 + (q / f) ** 4) ** .5, len(x))
def pluck(m, d=.9):      # soft wooden mallet
    t = T(d); f = hz(m); return (np.sin(2*np.pi*f*t) * np.exp(-t*6) + .35*np.sin(2*np.pi*4*f*t) * np.exp(-t*22)) * np.minimum(1, t*400)
def bass(m, d=1.0):
    t = T(d); f = hz(m); return (np.sin(2*np.pi*f*t) + .3*np.sin(4*np.pi*f*t)) * np.exp(-t*3.2) * np.minimum(1, t*200)
def pad(ms, d, a=1.5):
    t = T(d); env = np.minimum(1, t/a) * np.minimum(1, (d-t)/a); return sum(np.sin(2*np.pi*hz(m)*t + .6*np.sin(2*np.pi*.23*t+m)) + .25*np.sin(4*np.pi*hz(m)*t) for m in ms) * env / len(ms)
def click(): t = T(.12); return noise(.12) * np.exp(-t*160) + .7*np.sin(2*np.pi*1900*t) * np.exp(-t*90)
def swish(d=.4): t = T(d); return lowpass(noise(d), 2600) * np.sin(np.pi*t/d)**2
def thump(): t = T(.7); return np.sin(2*np.pi*(52*t + 6*(1-np.exp(-t*30)))) * np.exp(-t*7) + .5*lowpass(noise(.7), 900) * np.exp(-t*40)

# lamp and tiptoe theme (A minor); it stops dead at the stamp
put(1.2, click(), .5, -.2); put(1.32, click(), .3, -.2)
hum = T(26.5); put(1.4, np.sin(2*np.pi*100*hum) * np.minimum(1, hum) * .02, 1, -.2, 0)
beat = .5; bl = [33, 33, 29, 28]; tune = [57, 60, 64, 63, 64, 60, 57, 56]
for i in range(int((23.2 - 2) / beat)):
    t = 2 + i * beat; b = i // 8
    if i % 2 == 0: put(t, bass(bl[b % 4] + (12 if i % 4 else 0)), .30)
    if t > 5.8 and not 18.4 < t < 20.4: put(t, pluck(tune[(i * 3 + b) % 8] + 12 * (i % 5 == 4)), .10, .35)
# clue cards: each doubling of the odds steps the note up
for a in (6.3, 8.8, 11.3, 14.4, 20.55, 21.15, 21.7, 22.2): put(a, swish(), .22, .3)
for n, h in enumerate((8, 10.4, 12.9, 21, 21.6, 22.15, 22.65)):
    m = (64, 67, 69, 72, 76, 79, 84)[n]; put(h, pluck(m, 1.4), .34, .4); put(h + .07, pluck(m + 12, 1.0), .12, .5)
put(15.2, pluck(52, .8), .3); put(15.45, pluck(52, .8), .3)           # both the same: a dull repeated note
put(18.7, swish(.9), .4, .6); put(19.8, thump(), .18, .6)
put(23.45, thump(), .95); put(23.45, sum(pluck(m, 2.2) for m in (57, 64, 69, 73)), .13)
# the dark side of the room
put(27.6, pad([33, 40, 45], 9.2, 2.2), .22); put(27.9, swish(2.8), .10, .2)
put(30.7, bass(41, 2.5), .45, .3); put(31.6, pluck(65, 1.6), .2, .3); put(32.4, pluck(64, 2), .2, .3)
for x in (35.2, 35.3): put(x, click(), .45, .5)
put(35.35, thump(), .6, .4); put(35.35, sum(bass(m, 3.4) for m in (45, 52, 53, 59)), .16, .3)
# rulers
put(40.4, pad([53, 57, 60, 64], 11.2), .13)
for t, m in ((41, 60), (41.25, 64), (42.9, 67), (45.9, 53), (48.4, 59)): put(t, pluck(m, 1.6), .26, -.4 if m > 59 else .5)
t = T(1.8); put(46.8, np.sin(2*np.pi*np.cumsum(hz(57) * 2 ** (t / 1.8)) / SR) * np.sin(np.pi*t/1.8), .10, .3)
# one tick for every fooled team
put(51, pad([50, 57, 62], 13.4), .12)
for n0, a, pan in ((20, 55.3, -.5), (36, 59.5, .5)):
    for i in range(n0): put(a + i * .045, pluck(74 + (i // 10) * 2, .25), .13, pan, .1)
put(59.5 + 36 * .045 + .1, thump(), .4, .5)
# a second lamp, and the theme resolves to major
put(64.4, pad([45, 52, 57, 61], 11.5), .17)
for i, m in enumerate((57, 61, 64, 69, 73, 76, 73, 69) * 2): put(65 + i * .5, pluck(m + (12 if i > 7 else 0)), .12, .3)
for x in (68.2, 68.32): put(x, click(), .5, .6)
put(68.4, sum(pluck(m, 2.4) for m in (69, 73, 76)), .16, .4)
put(75.2, pad([45, 52, 57, 64], 4.7, 1.2), .18); put(75.6, pluck(69, 2.5), .22); put(76.1, pluck(76, 2.5), .2); put(76.9, pluck(71, 3), .16)

ir = np.stack([lowpass(noise(1.8), 3500) for _ in "ab"], 1) * np.exp(-T(1.8) * 3.4)[:, None]; n = len(mix) + len(ir)
w = np.fft.irfft(np.fft.rfft(wet, n, axis=0) * np.fft.rfft(ir, n, axis=0), n, axis=0)[: len(mix)]
out = mix + w / np.abs(w).max() * .22; out = np.tanh(out / np.abs(out).max() * 1.5) * .8; out[-SR:] *= np.linspace(1, 0, SR)[:, None]
with wave.open(sys.argv[1], "wb") as f:
    f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((out * 32767).astype("<i2").tobytes())
