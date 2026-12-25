"""Measure the pitch in the finished film and convert it back to a correlation. python3 check_sound.py film.mp4"""
import subprocess,sys,numpy as np
s=44100;a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',sys.argv[1],'-ac','1','-ar',str(s),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32);bad=0
for n,t0,t1,want in(('real data',42.6,44.3,.774),('shuffled once',50.5,53.8,.772),('shuffled twice',57.5,58.3,.772),('citations only',69.2,70.2,-.062)):
    x=a[int(t0*s):int(t1*s)];f=np.fft.rfftfreq(1<<20,1/s);m=np.abs(np.fft.rfft(x*np.hanning(len(x)),1<<20));k=(f>90)&(f<400);p=f[k][m[k].argmax()];r=np.log2(p/110)/2;bad+=abs(r-want)>.01;print(f'{n:15s} {p:6.1f} Hz  ->  rho {r:+.3f}  (data {want:+.3f})')
sys.exit(int(bad>0))
