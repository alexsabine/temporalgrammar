"""Gather every film's raw composition into studio packages.
Heavy media (silent picture, music-only, voice-only) go to OUT/<film>/media/ for a GitHub Release;
light material (script, timing, subtitles, reading script, source code) go to OUT/<film>/ for the repository."""
import json, os, shutil, subprocess, glob, sys
S = '/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad'
C = '/home/user/care'; PH = '/home/user/Phoenix-1-/MUSEUM'
OUT = '/home/user/care/studio-build/out'

def run(cmd): subprocess.run(cmd, check=True)
def dur(f): return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f]).strip())
def pic_from_video(src, out): run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-an', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out])
def pic_from_frames(d, out, fps=24):
    first = sorted(os.listdir(d))[0]; ext = first.split('.')[-1]; n = len(first.split('.')[0])
    run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', f'{d}/%0{n}d.{ext}', '-c:v', 'libx264', '-crf', '21', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out])
def mp3(src, out): run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-c:a', 'libmp3lame', '-b:a', '256k', out])
def fmt(t): h, r = divmod(t, 3600); m, s = divmod(r, 60); return f'{int(h):02d}:{int(m):02d}:{s:06.3f}'.replace('.', ',')
def mmss(t): return f'{int(t // 60)}:{t % 60:04.1f}'

def write_text(film, title, cues, total, notes):
    d = f'{OUT}/{film}'; os.makedirs(d, exist_ok=True)
    json.dump(dict(title=title, total=total, cues=cues), open(f'{d}/timing.json', 'w'), ensure_ascii=False, indent=1)
    open(f'{d}/subtitles.srt', 'w').write(''.join(f'{i+1}\n{fmt(a)} --> {fmt(b)}\n{t}\n\n' for i, (a, b, t) in enumerate(cues)))
    lines = [f'# {title}: reading script', '',
             f'{len(cues)} lines, {sum(len(c[2].split()) for c in cues)} words, {mmss(total)} in total.', '',
             'Each line has a time slot. To read to the picture, start each line at its time and finish within its slot;',
             'or record the whole script with a clear pause between lines and let `studio/tools/voiceover.py` place them.', '',
             '| # | starts | slot (s) | line |', '|---|---|---|---|']
    lines += [f'| {i+1} | {mmss(a)} | {b - a:.1f} | {t} |' for i, (a, b, t) in enumerate(cues)]
    if notes: lines += ['', notes]
    open(f'{d}/READING_SCRIPT.md', 'w').write('\n'.join(lines) + '\n')

def copy_src(film, files):
    d = f'{OUT}/{film}/source'; os.makedirs(d, exist_ok=True)
    for f in files:
        for g in glob.glob(f):
            if os.path.isdir(g): shutil.copytree(g, f'{d}/{os.path.basename(g)}', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.wav', '*.mp4', 'frames'))
            elif os.path.getsize(g) < 3_000_000: shutil.copy(g, d)

def media(film): d = f'{OUT}/{film}/media'; os.makedirs(d, exist_ok=True); return d
def cues_of(t): return [[round(a, 2), round(b, 2), x] for a, b, x in t['cues']]

def frames_film(film, title, D, extra_src, notes='', fps=24):
    t = json.load(open(f'{D}/timing.json')); m = media(film)
    if '--text' not in sys.argv:
        pic_from_frames(f'{D}/frames', f'{m}/{film}__picture.mp4', fps)
        if os.path.exists(f'{D}/song.wav'): mp3(f'{D}/song.wav', f'{m}/{film}__music.mp3')
        if os.path.exists(f'{D}/voice_m.wav'): mp3(f'{D}/voice_m.wav', f'{m}/{film}__voice.mp3')
    write_text(film, title, cues_of(t), t['total'], notes)
    copy_src(film, [f'{D}/script.json', f'{D}/maths.json', f'{D}/*.py'] + extra_src)

FILMS = sys.argv[1:] if len(sys.argv) > 1 and sys.argv[1] != '--text' else ['equanimity', 'golgonooza', 'more-than-one-ruler', 'the-wall-and-the-beach', 'the-door', 'first-face', 'the-other-hand', 'held', 'potters-wheel', 'two-museums', 'albion-rose']
FILMS = [f for f in FILMS if not f.startswith('--')]

for film in FILMS:
    print('==', film, flush=True)
    if film == 'equanimity':
        E = f'{S}/eqfilm'; t = json.load(open(f'{E}/timing.json')); m = media(film)
        if '--text' not in sys.argv:
            pic_from_video(f'{E}/picture.mp4', f'{m}/{film}__picture.mp4'); mp3(f'{E}/song.wav', f'{m}/{film}__music.mp3'); mp3(f'{E}/voice_m.wav', f'{m}/{film}__voice.mp3')
        write_text(film, 'Equanimity', cues_of(t), t['total'], '')
        copy_src(film, [f'{E}/script.json', f'{E}/*.py', f'{C}/equanimity/*.py'])
    elif film == 'golgonooza': frames_film(film, 'Golgonooza', f'{C}/film5', [f'{C}/film5/maths_path.json', f'{C}/film5/*.js', f'{C}/film5/*.md', f'{C}/film5/london_*.png'])
    elif film == 'more-than-one-ruler': frames_film(film, 'More than one ruler', f'{C}/film6', [])
    elif film == 'the-wall-and-the-beach': frames_film(film, 'The Wall and the Beach', f'{C}/film7', [f'{C}/film7/maths2.json', f'{C}/film7/sand.json', f'{C}/film7/okeeffe.jpg', f'{C}/film7/chapters.txt'],
                                                       'Chapters: see `source/chapters.txt`. The flower image is Georgia O\'Keeffe\'s, used with credit at the author\'s decision.')
    elif film == 'the-door': frames_film(film, 'The Door', f'{C}/film4', [f'{C}/film4/script-draft.md'])
    elif film == 'first-face': frames_film(film, 'First face (draft)', f'{C}/film2', [], 'Draft: the author has said this film needs more work before publication.')
    elif film == 'the-other-hand':
        D = f'{C}/film3'; t = json.load(open(f'{D}/timing.json')); m = media(film)
        if '--text' not in sys.argv: mp3(f'{D}/song.wav', f'{m}/{film}__music.mp3'); mp3(f'{D}/voice_m.wav', f'{m}/{film}__voice.mp3')
        write_text(film, 'The Other Hand', cues_of(t), t['total'],
                   'This piece is an interactive page (`drafts/the-other-hand/workshop/`), not a rendered video: the page plays the narration and moves the camera by `timing.json`. '
                   'For a new voice: record, make a new `timing.json` with `voiceover.py --timing-only`, mix voice and music to `story.mp3`, then run `workshop/build.py`.')
        copy_src(film, [f'{D}/script.json', f'{D}/maths.json', f'{D}/*.py'])
    elif film == 'held':
        N = json.load(open(f'{C}/narration_timing.json')); P = {'p00': 2, 'p01': 2.5, 'p02': 3, 'p03': 3, 'p04': 3.5, 'p05': 3, 'p06': 3, 'p07': 3.5, 'p08': 5, 'h06': 3, 'h07': 4, 'h08': 5.5, 'h09': 7, 'h10': 4, 'h11': 7}
        cues = []; t0 = 0
        for c in N:
            cues += [[round(t0 + a, 2), round(t0 + b, 2), x] for a, b, x in c['cues']]; t0 += c['dur'] + P[c['id']]
        m = media(film)
        if '--text' not in sys.argv:
            pic_from_video(f'{S}/vid/held.mp4', f'{m}/{film}__picture.mp4'); run(['ffmpeg', '-v', 'error', '-y', '-i', f'{S}/vid/held.mp4', '-vn', '-c:a', 'libmp3lame', '-b:a', '256k', f'{m}/{film}__voice.mp3'])
        write_text(film, 'Held', cues, dur(f'{S}/vid/held.mp4'), 'The film is a recording of the interactive piece `museum/studio/held.html` (Phoenix MUSEUM); its sound is narration only, no music.')
        copy_src(film, [f'{C}/narration.json', f'{C}/narration_timing.json', f'{S}/vid/assemble.py', f'{S}/vid/rh.js', f'{PH}/studio/src/held'])
    elif film == 'potters-wheel':
        I = json.load(open(f'{S}/vid/wheel/info.json')); cues = []
        NT = {c['id']: c for c in json.load(open(f'{PH}/studio/src/potters-wheel/narration_timing.json'))}
        for c in I['ch']:
            cues += [[round(c['t0'] + c['lead'] + a, 2), round(c['t0'] + c['lead'] + b, 2), x] for a, b, x in NT[c['id']]['cues']]
        m = media(film)
        if '--text' not in sys.argv:
            pic_from_video(f'{S}/vid/wheel.mp4', f'{m}/{film}__picture.mp4'); run(['ffmpeg', '-v', 'error', '-y', '-i', f'{S}/vid/wheel.mp4', '-vn', '-c:a', 'libmp3lame', '-b:a', '256k', f'{m}/{film}__voice.mp3'])
        write_text(film, "The potter's wheel", cues, I['total'], 'A recording of the interactive piece `museum/studio/potters-wheel.html`; narration only. Chapter start times are in `source/info.json`.' + ('' if cues else ' Line-level timing was not kept for this film: chapter timing only.'))
        copy_src(film, [f'{S}/vid/wheel/info.json', f'{S}/vid/assemble.py', f'{S}/vid/rw.js', f'{PH}/studio/src/potters-wheel'])
    elif film == 'two-museums':
        m = media(film)
        if '--text' not in sys.argv: pic_from_video(f'{PH}/film/two_museums_silent.mp4', f'{m}/{film}__picture.mp4')
        srt = open(f'{PH}/film/narration.srt').read()
        cues = []
        for blk in srt.strip().split('\n\n'):
            ls = blk.split('\n')
            if len(ls) >= 3 and '-->' in ls[1]:
                def p(s): h, mi, rest = s.strip().split(':'); se, ms = rest.split(','); return int(h) * 3600 + int(mi) * 60 + int(se) + int(ms) / 1000
                a, b = ls[1].split('-->'); cues.append([round(p(a), 2), round(p(b), 2), ' '.join(ls[2:])])
        write_text(film, 'Two museums and a tunnel', cues, 180.0, 'Written in the first person for Alexander\'s own voice. Variants of the narration are in `source/` (darwin, edges, process, sympoiesis). '
                   'The second museum is never named, and the person it was made for must not be named in the film, captions, file names or anything published with it.')
        copy_src(film, [f'{PH}/film/SCRIPT.md', f'{PH}/film/*.srt', f'{PH}/film/make'])
    elif film == 'albion-rose':
        V = f'{S}/film5/v5'; t = json.load(open(f'{V}/timing.json')); m = media(film)
        if '--text' not in sys.argv:
            pic_from_video(f'{V}/picture.mp4', f'{m}/{film}__picture.mp4'); mp3(f'{V}/bed.wav', f'{m}/{film}__music.mp3'); mp3(f'{V}/voice_m.wav', f'{m}/{film}__voice.mp3')
        write_text(film, 'Albion Rose', cues_of(t), t['total'], 'Published on albionrose.ai (`films/albion-rose.mp4`).')
        copy_src(film, [f'{V}/script.json', f'{V}/*.py', f'{V}/whalesong.json', f'{S}/film5/film.py', f'{S}/film5/*.js'])
    print('  ok', flush=True)
