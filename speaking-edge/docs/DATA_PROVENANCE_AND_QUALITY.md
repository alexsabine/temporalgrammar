# Dataset provenance, manifest and data-quality report

## Provenance

| | |
|---|---|
| Dataset | Zou, X. (2021). *Synchronous data of wave and hydrophone records.* CC BY 4.0. |
| DOIs | Mendeley Data doi:10.17632/ymwfns96jr.1; Zenodo doi:10.5281/zenodo.5778384 |
| Retrieved | 2026-12-22 (UTC), programmatically, by `scripts/00_fetch_data.py` |
| Route | Mendeley's file endpoint answered a Cloudflare browser challenge (an HTML page, 5 kB) to a non-interactive client. The archives were therefore downloaded from the Zenodo deposit of the same dataset and **verified against the SHA-256 hashes published by Mendeley's public API** for its copies. The two repositories hold byte-identical files. |
| Publication | Zou, X., Babanin, A. V., Schulz, E. W., Manasseh, R., & Guan, C. (2022). Passive acoustic determination of spectral wave breaking dissipation. *J. Phys. Oceanogr.* 52(11), 2807–2823. doi:10.1175/JPO-D-21-0307.1. (Five authors; the brief lists three.) |

| File | Bytes | MD5 (Zenodo) | SHA-256 (Mendeley API; matches download) |
|---|---|---|---|
| `Laboratory.zip` | 38,735,039 | b589c214b2730da7e2dde87cc86f5991 | fda276c4c4c7f1547e8faec830cff50a9a4b08a3e0392cbf5e5ac08bca6e64b1 |
| `Lake George.zip` | 445,031,115 | efe38a864abea4c7a17d506c3d17f300 | 20628b882e1828652e5384a4b10831cc450c0947a77ad50bb89498a4e44e6a8e |

Total 483.8 MB (the brief says "approximately 461 MB", i.e. 461 MiB). Per-file SHA-256 of both
archives and all 88 extracted files: `results/dataset_manifest.csv`. Originals are kept
unchanged in `$SPEAKING_EDGE_DATA/raw` and `/extracted`; analysis reads them (or a `.npz`
cache of the parsed arrays) and never writes to them. The data are **not** redistributed in
this repository; `00_fetch_data.py` re-obtains and re-verifies them.

**Blocker.** The full text of Zou et al. (2022) could not be retrieved on 2026-12-22 (AMS
403/405; the one open copy, on an Ifremer server, returned 503 on repeated attempts). Only its
abstract and the authors' EGU21 abstract were read, together with the full text of the
predecessor paper (Manasseh et al. 2006, doi:10.1175/JTECH1853.1). Consequences are listed in
the report, §6.

## Formats found

**Laboratory** — 12 runs. `Hydrophone records/H_01…H_12`, `Wave records/W1/W1_01…12`,
`Wave records/W2/W2_01…12`. ASCII, one value per line, CRLF, no header, no extension.

**Lake George** — 26 record pairs named `DDHHMM.mmY` (31 Oct, 1 Nov, 15 Dec 1997; the names
match the record numbers in Manasseh et al. 2006, Table 1). Wave: ASCII as above.
Hydrophone: **Sun/NeXT `.au`, 16-bit linear PCM, big-endian, mono, header-declared 8000 Hz**.

## Documented properties against the files

| Documented | Finding | Verdict |
|---|---|---|
| Lab hydrophone 19,000 Hz | Files hold 1,120,000–1,160,000 samples = 58.9–61.1 s at 19 kHz, 1000.9 × the wave-probe sample count. A very strong narrow line (10⁴–10⁵ × background) sits at **50.32–50.38 Hz** in 11 of 12 records when the declared rate is used. If that line is 50.00 Hz mains pickup, the true rate is about 18,870 Hz (0.7 % low). | Consistent to within 0.7 %; the offset is unexplained. It rescales every lab frequency and Minnaert radius by 0.7 % and affects no conclusion. |
| Lab wave elevation 19 Hz | 1,139 (1,119; 1,159) samples, one fewer than hydrophone samples / 1000. Dominant wave frequency 0.81–1.02 Hz. | Consistent. |
| W1 before, W2 after breaking | W2 variance is lower than W1 in all 12 records (7 %–59 %). W2 lags W1 by 0.78–1.03 s; with deep-water phase speed that is a spacing of ≈1.5 m at all three wave frequencies. | Consistent. |
| Lab hydrophone in volts; 100 Pa/V | Values within ±3 V, zero mean. The 100 Pa/V figure is documented for the 2006 experiment (Manasseh et al., B&K 8103 + 2635); whether it applies unchanged to these runs could not be confirmed without the 2022 text. Pa axes in figures assume it. | Not verifiable here. |
| Lake George hydrophone 8,000 Hz | `.au` header says 8000; mains line at **49.98–50.01 Hz** in 19 of 26 records (the others have a stronger line elsewhere in the 40–70 Hz search band). | Confirmed. |
| Lake George wave 25 Hz | hydrophone samples / wave samples = 320.00–320.07 in 22 of 26 records (320.15, 321.0, 321.5 and 640 in the others; see problem 6). | Confirmed. |
| Field hydrophone "in volts" | The files hold **integer PCM counts** with a DC offset of ≈ +2,700 counts, not volts. Manasseh et al. (2006) state the recorder gain "cannot be confirmed". | Counts used; gain unknown; only gain-invariant features are compared. |
| "Raw data without any bandpass filtering" | Lab spectra extend from the wave frequency to Nyquist with mains harmonics; no digital band-pass. The field tape chain had an analogue 0.1–30 kHz band-pass before digitisation (2006 paper). | Consistent for the lab; qualified for the field. |

## Problems found

1. **Lab record 02**: hydrophone file is 1,120,000 samples (58.95 s) but W1/W2 are 1,139 samples
   (59.95 s). The low-frequency hydrophone pressure tracks W2 with the same lag and envelope
   correlation (r = 0.90) as in other records, so the files share their start and the
   hydrophone ends 1 s early. The common 58.9 s is used.
2. **Lab quantisation**: 0.5 %–14 % of successive hydrophone samples are identical; record 07
   has 445 k distinct values in 1.14 M samples. Total variation, hence Surplus, is sensitive to
   this floor.
3. **Lab mains**: 50 Hz and harmonics dominate the raw spectrum between 10 Hz and 1 kHz; the
   500 Hz high-pass leaves the harmonics above 500 Hz in place.
4. **Raw lab hydrophone is dominated by the wave's own pressure** (≈1 Hz, ±1–2 V), not by sound.
5. **Field clipping**: 9 records reach +32,767 and 4 reach −32,768. Events containing a clipped
   sample are dropped.
6. **Field length mismatches**: `312111.oc7` hydrophone is 40 min against a 20 min wave record
   (excluded from synchronised analysis); `151238.de7` and `311757.oc7` hydrophone files are
   3.8 s and 5.6 s longer than their wave records (kept; alignment at the start assumed).
7. **Field synchronisation** was by video-tape time stamp (2006 paper); sub-second alignment of
   hydrophone and wave gauge cannot be verified from the files.

Per-record numbers: `results/data_quality.csv`.

## Only 12 laboratory records

Every laboratory inference about *conditions* has n = 12. Wave-level analyses have 624 waves
but these are 12 clusters; all cross-validation, bootstrap and permutation respect that.
