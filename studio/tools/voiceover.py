#!/usr/bin/env python3
"""Put a new voice onto a film from the studio.

    python3 voiceover.py studio/<film> --voice my_reading.wav  [--media DIR] [--out film.mp4] [--lines DIR]
                                       [--no-subs] [--music-db -4] [--timing-only]

Inputs
  studio/<film>/timing.json     the lines and their time slots (the picture was cut to these)
  <media>/<film>__picture.mp4   the silent picture   } download from the repository's "studio" release
  <media>/<film>__music.mp3     the music only        } (default --media: studio/<film>/media)
  --voice  one continuous recording: read the lines in order with a clear pause (about a second) between lines
  --lines  or a folder of one file per line, named 001.wav, 002.wav ... (any audio format)

What it does
  1. Finds the spoken lines in your recording by their pauses, and matches them one-to-one with the script.
     If it finds more or fewer than the script has, it merges across the shortest pauses or splits at the
     longest pause inside a line, and tells you which lines it changed so you can check them.
  2. Starts each line at its original time. A line that runs past the next line's start is gently sped up
     (at most 12%); if it still does not fit, the following lines are pushed later and the report says so.
  3. Lays the voice over the music (music dips under the voice), burns in subtitles at the new times, and
     writes the MP4. It also writes the new timing.json and subtitles.srt beside it.
  --timing-only writes only the new timing (for pieces whose picture is driven by timing, e.g. The Other Hand,
  or to re-render a film from its source with the new pacing)."""
import argparse, json, os, subprocess, sys, tempfile, glob
import numpy as np

SR = 48000

def load(path):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'])
    return np.frombuffer(raw, np.float32).copy()

def segments(x, min_gap=0.55, floor_db=-42):
    win = int(0.02 * SR); n = len(x) // win
    e = 20 * np.log10(np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(1)) + 1e-9)
    thr = max(floor_db, np.percentile(e, 95) - 32)
    on = e > thr
    segs, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]: j += 1
            segs.append([i, j]); i = j
        else: i += 1
    merged = []
    for s in segs:
        if merged and (s[0] - merged[-1][1]) * 0.02 < min_gap: merged[-1][1] = s[1]
        else: merged.append(s)
    merged = [s for s in merged if (s[1] - s[0]) * 0.02 > 0.25]
    pad = 0.08
    return [[max(0, a * 0.02 - pad), min(len(x) / SR, b * 0.02 + pad)] for a, b in merged], e, thr

def fit_count(segs, n, e, thr):
    notes = []
    while len(segs) > n:                                   # merge across the shortest pause
        gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]; k = int(np.argmin(gaps))
        segs[k] = [segs[k][0], segs[k + 1][1]]; del segs[k + 1]; notes.append(f'merged at line {k + 1}')
    while len(segs) < n:                                   # split the longest line at its deepest pause
        k = int(np.argmax([b - a for a, b in segs])); a, b = segs[k]
        i0, i1 = int(a / 0.02) + 15, int(b / 0.02) - 15
        if i1 <= i0: break
        m = i0 + int(np.argmin(e[i0:i1])); t = m * 0.02
        segs[k:k + 1] = [[a, t], [t, b]]; notes.append(f'split line {k + 1}')
    return segs, notes

def fmt(t): h, r = divmod(t, 3600); m, s = divmod(r, 60); return f'{int(h):02d}:{int(m):02d}:{s:06.3f}'.replace('.', ',')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('film'); ap.add_argument('--voice'); ap.add_argument('--lines'); ap.add_argument('--media')
    ap.add_argument('--out'); ap.add_argument('--no-subs', action='store_true'); ap.add_argument('--music-db', type=float, default=-4.0)
    ap.add_argument('--timing-only', action='store_true'); a = ap.parse_args()
    film = os.path.basename(os.path.normpath(a.film)); media = a.media or os.path.join(a.film, 'media')
    T = json.load(open(os.path.join(a.film, 'timing.json'))); cues = T['cues']; total = T['total']
    if a.lines:
        files = sorted(glob.glob(os.path.join(a.lines, '*')))
        if len(files) != len(cues): sys.exit(f'{len(files)} files for {len(cues)} lines')
        clips = [load(f) for f in files]; notes = []
    else:
        x = load(a.voice); segs, e, thr = segments(x)
        print(f'found {len(segs)} spoken lines; the script has {len(cues)}')
        segs, notes = fit_count(segs, len(cues), e, thr)
        clips = [x[int(s * SR):int(t * SR)] for s, t in segs]
    # place: original start, speed up at most 12% to fit before the next start, else push later
    starts, out_cues, push, report = [], [], 0.0, []
    for i, (c, clip) in enumerate(zip(cues, clips)):
        st = max(c[0] + push, out_cues[-1][1] + 0.25 if out_cues else 0)
        nxt = cues[i + 1][0] + push if i + 1 < len(cues) else total
        d = len(clip) / SR; room = nxt - 0.3 - st; tempo = 1.0
        if d > room and room > 0: tempo = min(1.12, d / room)
        d2 = d / tempo
        if st + d2 > nxt - 0.3 and i + 1 < len(cues): push += st + d2 - (nxt - 0.3); report.append(f'line {i + 1} runs long: later lines pushed {push:.1f} s')
        if tempo > 1.0: report.append(f'line {i + 1} sped up {100 * (tempo - 1):.0f}%')
        starts.append((st, tempo)); out_cues.append([round(st, 2), round(st + d2, 2), c[2]])
    new_total = max(total + push, out_cues[-1][1] + 3)
    base = os.path.splitext(a.out or os.path.join(a.film, f'{film}-new-voice.mp4'))[0]
    json.dump(dict(title=T.get('title', film), total=round(new_total, 2), cues=out_cues), open(base + '.timing.json', 'w'), ensure_ascii=False, indent=1)
    open(base + '.srt', 'w').write(''.join(f'{i + 1}\n{fmt(s)} --> {fmt(e)}\n{t}\n\n' for i, (s, e, t) in enumerate(out_cues)))
    for n in notes + report: print(' ', n)
    if a.timing_only: print('wrote', base + '.timing.json'); return
    if push > 0.5: print(f'  note: the picture was cut to the old pacing; lines after the push will sit {push:.1f} s later than their pictures. '
                         'Consider tightening those readings, or re-rendering the picture from source/ with the new timing.')
    with tempfile.TemporaryDirectory() as td:
        v = np.zeros(int((new_total + 1) * SR), np.float32)
        for (st, tempo), clip in zip(starts, clips):
            if tempo > 1.0:
                p = os.path.join(td, 'c.wav'); q = os.path.join(td, 'd.wav')
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', p], input=clip.tobytes(), check=True)
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', p, '-af', f'atempo={tempo:.4f}', q], check=True); clip = load(q)
            i0 = int(st * SR); v[i0:i0 + len(clip)] += clip[:len(v) - i0]
        v /= max(1e-6, np.abs(v).max()) / 0.9
        vw = os.path.join(td, 'voice.wav')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', '-af', 'highpass=f=70,acompressor=threshold=-20dB:ratio=3:attack=5:release=120,loudnorm=I=-16:TP=-1.5', vw],
                       input=v.tobytes(), check=True)
        pic = os.path.join(media, f'{film}__picture.mp4'); mus = os.path.join(media, f'{film}__music.mp3')
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', pic, '-i', vw]
        if os.path.exists(mus):
            cmd += ['-i', mus]
            af = f'[2:a]volume={a.music_db}dB[m];[m][1:a]sidechaincompress=threshold=0.05:ratio=4:attack=20:release=400[md];[md][1:a]amix=inputs=2:normalize=0[a]'
        else: af = '[1:a]anull[a]'
        hold = f'tpad=stop_mode=clone:stop_duration={max(0.0, new_total - total) + 1:.2f}'      # hold the last frame if lines were pushed
        vf = f'[0:v]{hold}[v]' if a.no_subs else f"[0:v]{hold},subtitles='{base}.srt':force_style='FontName=Liberation Serif,Italic=1,FontSize=19,PrimaryColour=&H00302822,BackColour=&H30F0F3F6,OutlineColour=&H30F0F3F6,BorderStyle=3,Outline=6,Shadow=0,MarginV=22'[v]"
        cmd += ['-filter_complex', vf + ';' + af, '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', '-b:a', '160k', '-t', f'{new_total:.2f}', '-movflags', '+faststart', base + '.mp4']
        subprocess.run(cmd, check=True)
    print('wrote', base + '.mp4', base + '.srt', base + '.timing.json')

if __name__ == '__main__': main()
