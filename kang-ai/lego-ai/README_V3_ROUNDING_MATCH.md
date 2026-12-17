# V3 instance matching rounding fix

Applies on top of `lego_v3_library_retry.zip`. Original V2, existing normal/error MPDs and existing successful BLENDs are not modified.

Shuttle step 28 root/154 (60208.dat) and Space Base step 21 root/138/001 (32013.dat) have rounded nonorthogonal source matrices. Logs establish direct matching failure, not the measured Blender discrepancy. This patch reserves strict matches first, then permits a bounded fallback only for a unique part ID/color/position candidate with near-rigid, same-handed transforms, source nonorthogonality and maximum matrix entry discrepancy <= 0.0015. Original position tolerance 0.000001 m and strict matrix tolerance 0.0001 are unchanged. Unmatched/ambiguous objects still fail; all mesh objects must be consumed. Diagnostics report nearby candidates' actual position and matrix discrepancies. No forced relabeling or dropping geometry.

The runner migrates the exact prior library-retry signature after verifying recorded output hashes. It backs up geometry_state.before_rounding_fix.json and preserves completed tasks. Previously failed conversions may rerun the raw import; the existing recovery directory is preserved. Run the normal full scaleup geometry command so all workspaces migrate to the same code signature. Existing strict matches are not regenerated.

Install with `unzip -o ~/Downloads/lego_v3_rounding_match.zip` from project root after backing up the three scripts. Run `python3 -m unittest discover -s tests -p 'test_v3_rounding_match.py' -v`. Then run `python3 scripts/build_geometry_v3.py --plan results/v3_planning/scaleup_v31_plan.json --stop-after convert`. If a failure remains, grep MATCH DIAGNOSTIC, ROUNDING CANDIDATE, candidate= and Traceback from the relevant match log. Actual Mac Blender execution is not verified here.

Tests in the packaging environment: 11 new rounding tests, 7 geometry-fix tests, 8 library-retry tests, 6 preflight-cache tests (32 total). The two source matrices were tested against simulated polar orthogonalization, not measured Blender matrices.
