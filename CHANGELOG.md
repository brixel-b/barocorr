# Changelog

## 0.1.0 – 2026-12-22
- First version: regression-deconvolution BRF (`fit_brf`) with site-specific lag window
  (blocked cross-validation; BIC and plateau alternatives), Newey–West errors, optional
  Earth-tide terms, correction (`correct`), MeteoSwiss/logger readers, CLI.
- Tidal diagnostics (`barocorr.tides`): harmonic least squares with trend, spectra, pygtide wrapper.
- Synthetic wells (`barocorr.synthetic`) and tests.
- Tutorials: quickstart, lag window, confined vs unconfined (Thirlmere Lakes), pumping test (Montfleury).
- Montfleury (Geneva) case study: data and figure pipeline.
