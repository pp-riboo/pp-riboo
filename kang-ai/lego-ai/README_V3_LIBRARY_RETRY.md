# V3 library read retry patch

Target: installed Phase 2.2 geometry fix and preflight cache patch. No change to the geometry generator, renderer, plan, data or library files.

A metadata change during a complete read triggers a bounded retry (initial read + up to 3 retries). Only a full-length read with stable before/after metadata can be cached. Differing full-length bytes between retries fail; persistent churn fails. Existing timeouts still propagate. Cached hashes and the geometry fingerprint format are unchanged. Libraries must not be edited during a run.

The runner recognizes the exact previous runner and preflight hashes, with every other signature field unchanged. Under its existing workspace lock it verifies all recorded output hashes, backs up geometry_state.json to geometry_state.before_library_retry.json, and upgrades the signature without invalidating tasks. The subsequent preflight still verifies the content fingerprint. Unknown signatures and changed output files fail closed.

Stop existing geometry processes before installation. From the project root:

```bash
backup="backups/library_retry_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp scripts/build_geometry_v3.py scripts/v3/geometry_preflight.py "$backup/"
unzip -o ~/Downloads/lego_v3_library_retry.zip
python3 -m unittest discover -s tests -p 'test_v3_library_retry.py' -v
python3 scripts/build_geometry_v3.py --plan results/v3_planning/scaleup_v31_plan.json --stop-after convert
```

Expected: `[PREFLIGHT RETRY] ... changed=ctime_ns` (field varies) if metadata churn recurs, `[MIGRATE PASS] ... invalidated 0 error tasks` for existing matching workspaces, `[SKIP]` for verified completed tasks. If signature mismatch or repeated instability occurs, stop and inspect the new error; do not delete state or bypass verification. Local Mac filesystem and Blender integration not exercised in the test environment.
