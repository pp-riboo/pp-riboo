# V3 Phase 2.1 – Preflight I/O optimization

Install only after stopping the previous geometry runner (or after it completes).
From the project root, back up the two old Python files, then unzip with `-o`.
The patch replaces `scripts/build_geometry_v3.py` and `scripts/v3/geometry_preflight.py`, and adds `tests/test_v3_preflight_cache.py`. It does not replace any geometry algorithm, V2 file, MPD, plan or output.

- The first invocation indexes both libraries once, fingerprints the Shadow DAT library once and shares geometry content hashes across assemblies. The cache is written under `runs/v3_geometry/.library_cache/` (or the chosen runs-dir).
- Later invocations reuse hashes only when device, inode, file size, modification time and change time match. A fresh directory index still detects added/deleted files. Do not edit libraries while the runner is active. For a release-grade full content rehash, pass `--strict-library-hash`; it bypasses the on-disk cache but shares hashes within that invocation.
- Slow reads are reported after 5 seconds on the main POSIX CLI thread. A per-file content-read timeout of 180 seconds is attempted via SIGALRM; OS-level stalls can delay delivery, and directory indexing/stat operations are not subject to this timeout. Use `--library-read-timeout 300` for slow cloud-backed files or 0 to disable the timeout. Prefer keeping libraries downloaded locally.
- Exact legacy Phase 2 signatures are migrated only if all other signature fields and all completed output hashes match. A backup of each original state is kept as `geometry_state.phase2_original.json`; existing normal and error geometry is retained. The previous fingerprint formula is unchanged, so a previously passed preflight is checked for compatibility. If local source files differ from the shipped Phase 2, the migration fails safely rather than accepting mismatched code.
- Run `python3 -m unittest discover -s tests -p 'test_v3_preflight_cache.py' -v` and `python3 scripts/build_geometry_v3.py --stop-after preflight`.
- After a successful full preflight, run `python3 scripts/build_geometry_v3.py --stop-after connectivity` (includes snaps).

Verified in the sandbox: original 3 tests and new 6 tests passed; old and new reports matched on synthetic external and embedded geometry; migrated 135 completed tasks over 3 actual MPD assembly workspaces without recomputing normal models. Actual Mac library performance, cloud I/O, snaps, collision and Blender remain unverified here.
