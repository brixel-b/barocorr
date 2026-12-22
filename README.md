# barocorr

**Barometric correction of groundwater levels with a site-specific lag window, and tidal diagnostics.**

Water levels in open wells respond to atmospheric pressure. In confined aquifers the response is
instantaneous and constant (a single barometric efficiency); in unconfined aquifers under a thick
unsaturated zone it is **delayed**: the well feels a pressure change at once, the water table only
after air has diffused through the vadose zone, so the apparent efficiency fades over hours to days.
A single correction factor is then wrong, and can make things worse.

`barocorr` estimates the **barometric response function** (BRF) of each well by regression
deconvolution and removes the barometric component. The length of the response window is chosen
**from the local data** (blocked cross-validation), because it depends on site conditions:
vadose-zone thickness and air permeability, confinement, wellbore storage.

<p align="center"><img src="docs/img/delayed_barometric_response.png" width="720"></p>

## Install

```bash
pip install git+https://github.com/brixel-b/barocorr            # core: numpy, pandas, scipy, matplotlib
pip install "barocorr[examples] @ git+https://github.com/brixel-b/barocorr"   # + pygtide, ttim, jupyter
```

From a clone (development):

```bash
git clone https://github.com/brixel-b/barocorr && cd barocorr
python -m venv .venv && .venv\Scripts\activate     # Windows PowerShell; macOS/Linux: source .venv/bin/activate
pip install -e ".[examples,dev]"
pytest
```

`pygtide` (Earth tides) is optional. If it does not build on Windows, use
`conda install -c conda-forge pygtide`.

## Quick start

```python
import barocorr as bc

h = bc.read_series("well.csv", sep=";")                        # time;value (m); factor=bc.BAR_TO_M for bar
h = bc.clean_series(h, valid_range=(380, 383.5), spike_tol=0.05)
p = bc.fetch_meteoswiss("GVE", start="2025-11-01") * bc.HPA_TO_M  # download station pressure (cached), hPa -> m
# or from a file you downloaded: bc.read_meteoswiss("ogd-smn_gve_t_recent.csv")

res = bc.fit_brf(h, p, K="auto",                                 # lag window chosen from the data
                 calib=[("2026-01-01", "2026-01-27"), ("2026-03-12", "2026-10-31")],  # undisturbed periods
                 max_step=0.02)
print(res.summary())                 # BE at selected lags, window, plateau time, R²
h_corr = bc.correct(h, p, res)       # corrected levels at the original time stamps
```

### Swiss pressure data, downloaded automatically

`fetch_meteoswiss(station, start, end, param="prestas0")` downloads SwissMetNet data from
MeteoSwiss Open Government Data (`data.geo.admin.ch`): it reads the station's STAC catalogue entry to
find the decade, "recent" and "now" files, downloads only those covering the period, joins them and
caches them in `~/.cache/barocorr` (or `$BAROCORR_CACHE`). `nearest_station(lat, lon,
elevation_m=...)` lists the closest stations with a barometer:

```python
bc.nearest_station(46.23, 6.08, elevation_m=430)     # -> GVE Genève/Cointrin, ~4 km, barometer 412 m
p = bc.fetch_meteoswiss("GVE", start="2025-11-01", end="2026-12-20")    # 10-min QFE, hPa, UTC
```

Please credit MeteoSwiss when you use these data (the returned series carries `p.attrs["attribution"]`).

Command line:

```bash
barocorr --well well.csv --well-sep ";" --baro-station GVE \
         --calib 2026-01-01/2026-01-27 --calib 2026-03-12/2026-10-31 \
         --out corrected.csv --brf-out brf.csv --plot brf.png
```
(`--baro-station GVE` downloads the pressure for the well's period; use `--baro file.csv` for a local file.)

## Tutorials (`notebooks/`)

| Notebook | Data | What it shows |
|---|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | Montfleury well A (Geneva) | Correct one well in a few lines; outputs |
| [02_lag_window_selection](notebooks/02_lag_window_selection.ipynb) | synthetic + Montfleury | Why the window must follow local data; cross-validation, plateau; constant BE vs delayed BRF |
| [03_confined_vs_unconfined](notebooks/03_confined_vs_unconfined.ipynb) | Thirlmere Lakes GW075409 (NSW, Australia) + Montfleury | Instant (confined) vs delayed (unconfined) responses, Earth-tide lines, joint barometric + Earth-tide fit |
| [04_pumping_test_correction](notebooks/04_pumping_test_correction.ipynb) | Montfleury, Vieux-Bureau test | Barometric correction of a 30-day pumping test; drawdown derivative; Theis / Neuman-type fits (TTim) |

The full Montfleury analysis and its figures are reproduced by `examples/montfleury/run_all.py`.

## Method

Hourly first differences of water level are regressed on current and lagged first differences of
pressure (both in m of water; 1 hPa = 0.0101972 m):

$$\Delta h(t) = \sum_{k=0}^{K} a_k\,\Delta p(t-k)\;\Big[+\sum_{j=0}^{J} c_j\,\Delta \varepsilon(t-j)\Big] + c_0 + e(t)$$

$$\mathrm{BRF}(k)=\sum_{j\le k}a_j,\qquad \mathrm{BE}(k)=-\mathrm{BRF}(k),\qquad
h_{\mathrm{corr}}(t)=h(t)-\sum_{k=0}^{K}a_k\,[p(t-k)-\bar p]$$

(optional Earth-tide strain ε, Toll & Rasmussen 2007). Standard errors are Newey–West (HAC).

**Choosing K (`K="auto"`).** The calibration rows are split into 5 contiguous blocks. For every
candidate window (0–168 h) the BRF is fitted on 4 blocks and used to correct the 5th; the score is
the RMS of the corrected *levels* after high-pass filtering (periods < 5 days) in the held-out block,
i.e. the barometric noise left, out of sample. K is the **shortest window within 2 % of the best
score**. A plateau diagnostic (`t_eq`: lag after which BE stays within max(0.05, 2·s.e.) of its
long-lag value) warns when the window is shorter than the transient. Alternatives:
`select="bic"` (tends to truncate slow tails) and `select="plateau"`.

Examples of selected windows: Montfleury (unconfined, ~50 m vadose zone) A 48 h, B 48 h, C 24 h,
P 18 h; Thirlmere Lakes GW075409 (confined) 0 h.

### Reading a BRF

| Shape | Interpretation |
|---|---|
| ≈ constant, BE 0.2–0.7 | confined aquifer; instantaneous loading (BE relates to compressibility) |
| ≈ 0 at all lags | unconfined, vadose zone open to air |
| starts near 1, decays to ≈ 0 in hours–days | unconfined with a thick / poorly air-permeable vadose zone (Weeks 1979) |
| starts low, rises to a constant | confined with wellbore storage or skin (slow well–aquifer exchange) |
| starts at BE, decays to lower value | leaky / semi-confined |

Do **not** use the apparent BE of a delayed (unconfined) response to compute specific storage with
confined-aquifer formulas.

## Practical checklist

- Use **station-level** pressure (QFE), not sea-level pressure, close to the site.
- **Calibration windows** must exclude pumping tests, sensor handling and datum changes.
- Prefer ≥ 1–2 months of gap-free hourly data; lower `K_max` for short records.
- The BRF is assumed linear and constant in time; for seasonal effects fit winter and summer
  separately and compare.
- In confined wells with an Earth-tide signal, fit it jointly (`et=`, `et_lags=`).

## References

Butler, J.J. et al. (2011), Ground Water · Furbish, D.J. (1991), Water Resources Research ·
Rasmussen, T.C. & Crawford, L.A. (1997), Ground Water · Rau, G.C. et al. (2020), Hydrology and
Earth System Sciences · Rojstaczer, S. & Riley, F.S. (1990), Water Resources Research ·
Spane, F.A. (2002), Water Resources Research · Toll, N.J. & Rasmussen, T.C. (2007), Ground Water ·
Weeks, E.P. (1979), Water Resources Research.

## Data and licences

Code: MIT. Montfleury data: see [`data/README.md`](data/README.md). The Thirlmere Lakes example is
**downloaded at run time** from the [HydroGeoSines](https://github.com/HydroGeoSines/HydroGeoSines)
repository (CC BY-NC-ND 4.0) and is not redistributed here. Pressure data: MeteoSwiss Open
Government Data (station Genève-Cointrin).

## Citation

See `CITATION.cff`.
