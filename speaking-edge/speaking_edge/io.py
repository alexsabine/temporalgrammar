"""Loading of the Zou (2021) laboratory and Lake George records. Originals are never modified."""
import os, glob
import numpy as np

DATA = os.environ.get("SPEAKING_EDGE_DATA", "/home/user/speaking-edge-data")
LAB_FS_H, LAB_FS_W = 19000.0, 19.0
FIELD_FS_H, FIELD_FS_W = 8000.0, 25.0
LAB_PA_PER_V = 100.0
LAB_IDS = list(range(1, 13))


def _cache(name):
    d = os.path.join(DATA, "cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def load_lab(i):
    """Returns dict h (V, 19 kHz), w1, w2 (m, 19 Hz) for record i in 1..12."""
    c = _cache(f"lab_{i:02d}.npz")
    if os.path.exists(c):
        d = np.load(c)
        return dict(h=d["h"], w1=d["w1"], w2=d["w2"])
    base = os.path.join(DATA, "extracted", "Laboratory")
    h = np.loadtxt(f"{base}/Hydrophone records/H_{i:02d}")
    w1 = np.loadtxt(f"{base}/Wave records/W1/W1_{i:02d}")
    w2 = np.loadtxt(f"{base}/Wave records/W2/W2_{i:02d}")
    np.savez(c, h=h, w1=w1, w2=w2)
    return dict(h=h, w1=w1, w2=w2)


def field_ids():
    base = os.path.join(DATA, "extracted", "Lake_George", "Hydrophone records")
    return sorted(os.path.basename(f)[1:] for f in glob.glob(base + "/z*"))


def read_au(path):
    """Minimal Sun/NeXT .au reader (big-endian header). Returns (int16 array, fs, header dict)."""
    with open(path, "rb") as f:
        b = f.read()
    magic = b[:4]
    off, size, enc, fs, ch = np.frombuffer(b[4:24], dtype=">u4")
    if magic != b".snd" or enc != 3 or ch != 1:
        raise ValueError(f"unexpected .au header in {path}: {magic!r} enc={enc} ch={ch}")
    n = (len(b) - int(off)) // 2
    x = np.frombuffer(b, dtype=">i2", count=n, offset=int(off))
    return x, float(fs), dict(offset=int(off), declared_size=int(size), encoding=int(enc),
                              fs=int(fs), channels=int(ch), n_samples=int(n))


def load_field(fid):
    """Returns dict h (int16 counts as float, 8 kHz; gain unknown), w (m, 25 Hz), header."""
    c = _cache(f"field_{fid}.npz")
    base = os.path.join(DATA, "extracted", "Lake_George")
    x, fs, hdr = read_au(f"{base}/Hydrophone records/z{fid}")
    if os.path.exists(c):
        w = np.load(c)["w"]
    else:
        w = np.loadtxt(f"{base}/Wave records/W_{fid}")
        np.savez(c, w=w)
    return dict(h=x.astype(float), w=w, fs=fs, header=hdr)
