# Real data (human-supplied)

Licensed-data criteria (P02-C06, P11-C02) read files under `$SATOBS_DATA` (default `data_external/`). Agents never authenticate to Earthdata.

Download with your own NASA Earthdata login: OPERA L3 DISP-S1 and DISP-S1-STATIC for one small area (a few frames, 10 to 30 epochs) plus GNSS time series for stations inside it. Record every file and its sha256 in `data_external/MANIFEST.json`. Exact short names, area and counts are fixed when Phase 02 begins.

## MANIFEST.json schema (`data_external/MANIFEST.json`, P02-C06)

A JSON object `{"schema": 1, "files": [ ... ]}`. One entry per file; a STATIC set has one entry per layer file. Every field is required; use `null` only where stated.

| field | type | meaning |
|---|---|---|
| `name` | str | file basename, exactly as downloaded, relative to the manifest's directory tree root (subdirectory allowed, e.g. `opera/disp/<name>`: give the path relative to `data_external/`) |
| `size_bytes` | int | size in bytes of the file on disk |
| `sha256` | str | 64 lowercase hex characters |
| `product` | str | the product short name as listed by Earthdata for the collection the file came from (copy it, do not retype from memory) |
| `product_version` | str | the file's own version string (DISP: `/identification/product_version`; STATIC: the version tag in the file name or the GeoTIFF tags), verbatim |
| `role` | str | `"disp"` or `"static"` |
| `layer` | str or null | for `static`: one of `"line_of_sight_enu"`, `"dem"`, `"layover_shadow_mask"`; `null` for `disp` |
| `source_url` | str | the Earthdata download URL of the file (no token, no cookie, no query credential) |
| `download_date` | str | ISO date `YYYY-MM-DD` of the download |

Example entry (values are placeholders):

```json
{"schema": 1, "files": [{"name": "opera/disp/<file>.nc", "size_bytes": 0, "sha256": "<64 hex>", "product": "<short name>",
  "product_version": "<as in file>", "role": "disp", "layer": null, "source_url": "https://...", "download_date": "YYYY-MM-DD"}]}
```

## P02-C06 and the file inspection: what the human does

Agents never authenticate to Earthdata and never download. The human does steps 1 to 5.

1. Log in to NASA Earthdata with your own account (Earthdata Search in a browser, or `earthaccess` run by you in your own shell; do not paste credentials into the repository, a script in the repository, or chat).
2. Choose ONE small frame. Download for that frame:
   - ONE real OPERA L3 DISP-S1 file (a `.nc`);
   - ONE OPERA L3 DISP-S1-STATIC set for the same frame: the three layer files `line_of_sight_enu`, `dem`, `layover_shadow_mask` (GeoTIFF, one file per layer).
   The exact collection short names, frame, and 10 to 30 epochs per frame for the full C06 set are fixed by the human decision Q4 (open); for the inspection only the one DISP file and one STATIC set are needed. Expected file sizes are not stated in the PSDs; record what you get in `size_bytes` and do not rely on any estimate.
3. Put the files under `C:\Users\visha\sat-obs\data_external\opera\` (suggested: `opera\disp\` for the `.nc`, `opera\static\` for the three GeoTIFFs). `data_external/` is gitignored; the files are never committed.
4. Compute each sha256 and the size, then write `data_external/MANIFEST.json` per the schema above. PowerShell: `Get-FileHash -Algorithm SHA256 <file> | Select-Object -ExpandProperty Hash` (lowercase it) and `(Get-Item <file>).Length`. Git Bash: `sha256sum <file>` and `stat -c %s <file>`.
5. Inspect and commit the inspection record only (design phase-02 section 8.4): for the DISP file, `h5dump -A` or `h5py` output for `/time` and `/reference_time` (attributes and values), `/spatial_ref` attributes, `/displacement` `_FillValue`, `/identification/product_version`, dataset shapes; for the STATIC layers, `gdalinfo` or `rasterio` tags (dtype, units, nodata, CRS, geotransform). Save the verbatim tool output as `docs/decisions/opera_file_inspection.md` with, per file, its basename, sha256, product_version and the read date. Commit that record; never commit the data files. The architect then rewrites the NOT_STATED text facts from the record.

Queue line for C06: `scripts/vast/queue.txt` is a GPU queue (`PHASE CRITERION_ID pytest-command`, run on Vast.ai instances) and C06 is a CPU `licensed_data` criterion, so it is NOT added there. C06 runs locally, once the manifest exists, as `uv run pytest tests/validation/io/test_opera_real.py -m licensed_data` with `SATOBS_DATA` unset (default `data_external/`) or set to the data root.
