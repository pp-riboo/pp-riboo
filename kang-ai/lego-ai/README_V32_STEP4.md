# V3.2 step 4 - freeze reviewed pilot cameras
Additive only. Requires steps 1-3. Policy pins the exact uploaded target/report/review snapshots; eight complete-coverage views proposed for approval, Peacock 42 deferred (root/108/001 36 estimated visible pixels). Running with --accept-reviewed-pilot explicitly accepts this proposal. Verifies the local step-3 completion manifest and every listed file hash before writing a separate canonical manifest. Does not alter the original nine-stage plan, render, train, or approve official manual mapping. The new contract records desired matched angle ablations for the future renderer only. Compare all conditions on the same eight stages, same error states and held-out samples. A deferred stage is not a normal label. Original PNGs and local completion bundle were not available in author environment; actual JSON snapshots validated with mocked image hashes; synthetic tests cover file integrity. No physical camera angle or AI performance validation.

```
python3 -m unittest discover -s tests -p 'test_v32_canonical.py' -v
python3 scripts/build_v32_canonical.py --accept-reviewed-pilot
```
Expected 8 stages, 45 new targets, 1 deferred. Output results/v32_canonical/pilot_v32_canonical.json. If identical input files exist under multiple directories, specify --report and --review with the actual paths. If the exact SHA differs, do not bypass the check; review the new snapshot first.
