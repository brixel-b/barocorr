# Data

## `montfleury/` – Montfleury aquifer, Meyrin (Geneva, Switzerland)

Unconfined gravel aquifer (alluvions anciennes, Montfleury channel), water table ~50 m deep under a
thick unsaturated zone with local moraine; saturated thickness ~5–8 m. Loggers around the
Vieux-Bureau well, including a 30-day constant-rate pumping test (72 m³/h,
28 Jan 2026 10:00 – 27 Feb 2026 11:20 local time).

| File | Logger | Quantity | Unit | Notes |
|---|---|---|---|---|
| `well_A_logger_019f5d_head_m.csv` | …019f5d | head | m a.s.l. | observation well; gaps May–Sep 2026 |
| `well_B_logger_74f836_head_m.csv` | …74f836 | head | m a.s.l. | observation well; starts Dec 2025; isolated spikes |
| `well_C_logger_019d73_head_m.csv` | …019d73 | head | m a.s.l. | most likely the pumped well (Vieux-Bureau); datum steps 27 Jan, 1–2 Mar, ~+0.4 m after the June 2026 gap |
| `well_P_logger_019d72_pressure_bar.csv` | …019d72 | raw sensor pressure | bar (×10.1972 → m of water) | observation well; muted barometric response (well head or vent?) |
| `cointrin_GVE_prestas0_2026.csv` | MeteoSwiss SMN, Genève-Cointrin (GVE) | station pressure QFE (`prestas0`) | hPa | 10 min, UTC, 1 Jan – 19 Dec 2026 |

Logger files: `;`-separated, columns `time` (ISO, UTC), `value`, `val_id`, `units`, `commandId`;
10–30 min steps, 1 mm (0.1 mbar) resolution.

Well identities are **not** given in the files. In the pumping-test tutorial, A and P are
**assumed** to be the observation wells Emma Kammacher (r = 139 m) and OM Pharma PZ (r = 224 m),
identified from drawdown magnitude — to be confirmed.

Source and terms: groundwater data from the Geneva monitoring network (State of Geneva / partners)
— **check publication rights before making this repository public**. Pressure: MeteoSwiss Open
Government Data (attribution: MeteoSwiss), subset of `ogd-smn_gve_t_recent.csv` (station, time,
`prestas0` only).

## Thirlmere Lakes GW075409 (not stored here)

Used in tutorial 03; downloaded at run time from the HydroGeoSines repository
(`tests/data/thirlmere_lakes/GW075409.1.2.csv`, CC BY-NC-ND 4.0, Rau et al.): 15-min groundwater
level (m), barometric pressure (m of water) and theoretical Earth tide (nstr), July–December 2018,
time zone UTC+10. Not redistributed because of its licence.
