# Changelog

## 0.2.0 – 2026-12-22
- `fetch_meteoswiss`: automatic, cached download of SwissMetNet data (MeteoSwiss OGD,
  data.geo.admin.ch); files discovered from the STAC catalogue, with a fallback to the naming scheme.
- `nearest_station` / `meteoswiss_stations`: closest stations with a barometer, distance and
  elevation difference.
- CLI: `--baro-station GVE` downloads the pressure for the well's period.
- Offline tests against a local copy of the data.geo.admin.ch layout. Not yet tested against
  the live service from the development environment.

## 0.1.0 – 2026-12-22
- First version: regression-deconvolution BRF (`fit_brf`) with site-specific lag window
  (blocked cross-validation; BIC and plateau alternatives), Newey–West errors, optional
  Earth-tide terms, correction (`correct`), MeteoSwiss/logger readers, CLI.
- Tidal diagnostics (`barocorr.tides`): harmonic least squares with trend, spectra, pygtide wrapper.
- Synthetic wells (`barocorr.synthetic`) and tests.
- Tutorials: quickstart, lag window, confined vs unconfined (Thirlmere Lakes), pumping test (Montfleury).
- Montfleury (Geneva) case study: data and figure pipeline.
