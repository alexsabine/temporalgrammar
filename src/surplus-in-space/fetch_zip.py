"""Remote zip over HTTP range requests: list, or extract chosen members."""
import sys, io, zipfile, urllib.request, os
class R(io.RawIOBase):
    def __init__(s, url):
        s.url = url; s.pos = 0
        q = urllib.request.Request(url, method='HEAD'); s.size = int(urllib.request.urlopen(q, timeout=60).headers['Content-Length'])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else (s.pos + o if w == 1 else s.size + o); return s.pos
    def read(s, n=-1):
        if n < 0: n = s.size - s.pos
        if n == 0 or s.pos >= s.size: return b''
        q = urllib.request.Request(s.url, headers={'Range': 'bytes=%d-%d' % (s.pos, min(s.size, s.pos + n) - 1)})
        b = urllib.request.urlopen(q, timeout=300).read(); s.pos += len(b); return b
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)
url = sys.argv[1]; z = zipfile.ZipFile(io.BufferedReader(R(url), 1 << 20))
if sys.argv[2] == 'list':
    for i in z.infolist(): print(i.file_size, i.filename)
else:
    out = sys.argv[3]
    for name in sys.argv[4:]:
        dst = os.path.join(out, name.replace('/', '__')); open(dst, 'wb').write(z.read(name)); print('got', dst)
