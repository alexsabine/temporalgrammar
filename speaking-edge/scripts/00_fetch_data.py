"""Download the Zou (2021) archives, verify checksums, extract. Originals are kept unchanged.

Primary source is Mendeley Data (doi:10.17632/ymwfns96jr.1). On 2026-12-22 its file endpoint
returned a Cloudflare browser challenge to non-interactive clients, so the identical archives
are taken from the Zenodo deposit (doi:10.5281/zenodo.5778384) and verified against the
SHA-256 hashes that Mendeley's own public API publishes for the same files.
"""
import hashlib, os, sys, urllib.request, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from speaking_edge.io import DATA

FILES = {
    "Laboratory.zip": dict(
        zenodo="https://zenodo.org/api/records/5778384/files/Laboratory.zip/content",
        mendeley="https://data.mendeley.com/public-files/datasets/ymwfns96jr/files/9b79a8a6-2213-43fc-bd7f-204c3d46d860/file_downloaded",
        sha256="fda276c4c4c7f1547e8faec830cff50a9a4b08a3e0392cbf5e5ac08bca6e64b1",
        md5="b589c214b2730da7e2dde87cc86f5991", size=38735039, out="Laboratory"),
    "Lake George.zip": dict(
        zenodo="https://zenodo.org/api/records/5778384/files/Lake%20George.zip/content",
        mendeley="https://data.mendeley.com/public-files/datasets/ymwfns96jr/files/01330f27-ad0b-412e-8652-61d3e4413b3b/file_downloaded",
        sha256="20628b882e1828652e5384a4b10831cc450c0947a77ad50bb89498a4e44e6a8e",
        md5="efe38a864abea4c7a17d506c3d17f300", size=445031115, out="Lake_George"),
}


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    raw = os.path.join(DATA, "raw")
    os.makedirs(raw, exist_ok=True)
    for name, m in FILES.items():
        path = os.path.join(raw, name)
        if not (os.path.exists(path) and digest(path, "sha256") == m["sha256"]):
            for src in ("zenodo", "mendeley"):
                try:
                    print("downloading", name, "from", src)
                    urllib.request.urlretrieve(m[src], path)
                    if digest(path, "sha256") == m["sha256"]:
                        break
                    print("  checksum mismatch from", src)
                except Exception as e:  # noqa
                    print("  failed:", e)
            else:
                raise SystemExit(f"could not obtain a verified copy of {name}")
        assert digest(path, "md5") == m["md5"]
        print("verified", name)
        out = os.path.join(DATA, "extracted", m["out"])
        if not os.path.isdir(out):
            os.makedirs(out)
            with zipfile.ZipFile(path) as z:
                z.extractall(out)
            for root, _, fs in os.walk(out):       # extracted originals are made read-only
                for f in fs:
                    os.chmod(os.path.join(root, f), 0o444)


if __name__ == "__main__":
    main()
