# Montfleury case study (Meyrin, Geneva)

Full analysis of the Montfleury loggers around the Vieux-Bureau pumping test: tidal analysis,
barometric response functions, barometric correction, pumping-test fits, and all figures.

```bash
pip install -e "../..[examples]"     # from this folder: barocorr + pygtide + ttim
python run_all.py                     # ~2–3 min; figures in figures/, intermediate files in work/
python run_all.py --skip-fits         # reuse the model fits
python run_all.py --only fig07 fig12  # selected figures
```

Site settings (files, units, calibration windows, test schedule, assumed well geometry, `BRF_K`) are
in `config.py`. `BRF_K = 72` reproduces the figures of the original analysis; `BRF_K = "auto"` uses
the data-driven window of each well (A 48 h, B 48 h, C 24–36 h, P 18 h).

| Script (`pipeline/`) | Figure (`figures/`) |
|---|---|
| `prepare.py` | intermediate files in `work/` |
| `fig01_tidal_spectra.py` | `montfleury_tidal_spectra.png` |
| `fig02_tidal_model_example.py` | `montfleury_tidal_model_example.png` |
| `fig03_wellC_full.py` | `wellC_full_timeseries.png` |
| `fig04_wellC_Aug_Oct.py` | `wellC_Aug-Oct2026.png` |
| `fig05_wellC_simulated_tides.py` | `wellC_simulated_tides_Aug-Oct2026.png` |
| `fig06_pumptest_detided.py` | `pumptest_detided.png` |
| `fig07_brf.py` | `barometric_response_functions.png` |
| `fig08_pumptest_baro_corrected.py` | `pumptest_baro_corrected.png` |
| `fig09_correction_decomposition.py` | `correction_decomposition.png` |
| `fig10_pressure_vs_wells.py` | `cointrin_vs_wells_A_P.png` |
| `fig11a_fit_models.py` → `fig11b_plot_fits.py` | `pumptest_model_fits.png` |
| `fig12_all_wells_raw_vs_corrected.py` | `all_wells_raw_vs_corrected.png` |
| `fig13_delayed_response.py` | `delayed_barometric_response.png` |
| `fig14_window_selection.py` | `barometric_window_selection.png` |

Assumptions: C is most likely the pumped well; A = Emma Kammacher and P = OM Pharma PZ are
assumed from drawdown magnitude (storage values scale with 1/r²); constant rate 72 m³/h; C has
suspected datum changes. See `../../data/README.md`.
