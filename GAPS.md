# Items not fully covered by archived artefacts

Named honestly rather than filled in:

1. `A9_A10_Timing` reports the modular WCET measurements. There is no synchronised end-to-end trace of the
   full chain on the target hardware, so the manuscript does not claim a certified end-to-end worst case.
2. `A14_Preregistration` carries the exported bundle and its timestamp. There is no third-party time
   stamping service receipt, so the manuscript says the criteria were fixed before the experiments and
   does not claim independent notarisation.
3. `A5_MAST_60Shot_Replay` contains two records of the same replay family: the per-shot aggregate
   (`figure5_replay.csv`, 2340 frames) and the per-frame log (`mast_frame_logs.csv`, 2400 rows). They
   disagree on the corrected/held split; both are shipped and the manuscript quotes the aggregate, with
   the discrepancy stated where the replay is described.
4. The 28315--28324 material has no instrument line-spread function, no wavelength axis, no chord
   geometry and no radiance calibration in the public store. The manuscript therefore reports a
   pixel-space line-shape consistency check and does not report a temperature or density inversion.
   MAST level2 does carry the calibrated analysed charge-exchange products (`t_i` in eV, `v_i` in m/s on a
   161-point major-radius grid, zarr v3); they were exported and tested as a reference. The test fails for
   absence of a usable overlap rather than for a negative result: only four chord/radius pairs survive the
   finite-value mask, which is too few to correlate, so no temperature comparison is claimed.
5. Model weights and the frozen bundle are referenced by hash in `A14_Preregistration`; the binary
   weights are not included in this package.
