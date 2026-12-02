# Real data (human-supplied)

Licensed-data criteria (P02-C06, P11-C02) read files under `$SATOBS_DATA` (default `data_external/`). Agents never authenticate to Earthdata.

Download with your own NASA Earthdata login: OPERA L3 DISP-S1 and DISP-S1-STATIC for one small area (a few frames, 10 to 30 epochs) plus GNSS time series for stations inside it. Record every file and its sha256 in `data_external/MANIFEST.json`. Exact short names, area and counts are fixed when Phase 02 begins.
