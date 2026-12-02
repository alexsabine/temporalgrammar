#!/usr/bin/env python3
"""Join rendered chunks, lay the narration under them, and encode an MP4 that streams (moov atom first). Usage: assemble.py held|wheel out.mp4 [crf]"""
import json, subprocess, sys, glob, os
which, out = sys.argv[1], sys.argv[2]; crf = sys.argv[3] if len(sys.argv) > 3 else '23'
V = os.path.dirname(os.path.abspath(__file__))
if which == 'held':
    N = json.load(open('/home/user/care/narration_timing.json')); P = {'p00':2,'p01':2.5,'p02':3,'p03':3,'p04':3.5,'p05':3,'p06':3,'p07':3.5,'p08':5,'h06':3,'h07':4,'h08':5.5,'h09':7,'h10':4,'h11':7}
    t = 0; aud = []
    for c in N: aud.append((t, '/home/user/care/audio/%s.mp3' % c['id'])); t += c['dur'] + P[c['id']]
    total = t; parts = sorted(glob.glob(V + '/held/*.mp4'))
else:
    I = json.load(open(V + '/wheel/info.json')); total = I['total']
    aud = [(c['t0'] + c['lead'], '/home/user/Phoenix-1-/MUSEUM/studio/potters-wheel-audio/%s.mp3' % c['id']) for c in I['ch']]; parts = sorted(glob.glob(V + '/wheel/*.mp4'))
lst = V + '/' + which + '_list.txt'; open(lst, 'w').write(''.join("file '%s'\n" % p for p in parts))
cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst]
for t0, f in aud: cmd += ['-i', f]
fc = ''.join('[%d:a]adelay=%d:all=1[a%d];' % (i + 1, round(t0 * 1000), i) for i, (t0, f) in enumerate(aud)) + ''.join('[a%d]' % i for i in range(len(aud))) + 'amix=inputs=%d:normalize=0:duration=longest[a]' % len(aud)
cmd += ['-filter_complex', fc, '-map', '0:v', '-map', '[a]', '-c:v', 'libx264', '-preset', 'slow', '-crf', crf, '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-g', '48', '-c:a', 'aac', '-b:a', '112k', '-ac', '2', '-t', '%.2f' % total, '-movflags', '+faststart', out]
subprocess.run(cmd, check=True); print(out, round(os.path.getsize(out) / 1e6, 1), 'MB', len(parts), 'parts', round(total, 1), 's')
