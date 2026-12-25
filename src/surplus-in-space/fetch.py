"""Fetch only the -results.xlsx tables of one species from Zenodo record 14931953, without downloading the whole zip.
Usage: python3 -I fetch.py <Rb|Pv|Hf|Pi> <empty folder>     then: python3 -I extract.py <folder> <species>.pkl"""
import sys, subprocess, os
sp, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
url = "https://zenodo.org/api/records/14931953/files/%s.zip/content" % sp
lst = subprocess.run([sys.executable, '-I', os.path.join(here, 'fetch_zip.py'), url, 'list'], capture_output=True, text=True).stdout.splitlines()
for n in sorted(l.split(' ', 1)[1] for l in lst if l.endswith('-results.xlsx')):
    if not os.path.exists(os.path.join(out, n.replace('/', '__'))):
        subprocess.run([sys.executable, '-I', os.path.join(here, 'fetch_zip.py'), url, 'get', out, n])
