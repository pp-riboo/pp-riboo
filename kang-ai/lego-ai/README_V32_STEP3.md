# V3.2 step 3 - visual review
Additive files only. Requires existing step 1 and 2 scripts and complete report. Uses native Blender 4.2.1 CPU Cycles, 16 samples, neutral lighting, original materials, exact selected camera. Outputs RGB and existing geometric mask side by side. No training, error-model reading, geometry modification, or automatic approval. Geometry and step 2 hashes checked. Transparent parts may disagree with geometric first-hit masks. Coverage is not accuracy. All nine stages including REVIEW_VISIBILITY are rendered for inspection; Peacock 42 must remain under review unless independently resolved. On a failed run, temporary previews are discarded and Blender failure log preserved. Successful review reused by verified output hash. Actual Mac Blender execution not tested in author environment.

From project root:

```
python3 -m unittest discover -s tests -p 'test_v32_review.py' -v
python3 scripts/build_v32_review.py --report results/v32_canonical/view_selection/pilot_v3_392faf6146ec/view_candidates_0196b19c3c3c.json
```

If the actual complete report path differs, use the path printed by step 2. Review sheet and JSON are printed. Do not treat PENDING_VISUAL_REVIEW as approval. No dataset rendering until review is accepted; official manual numbering still unverified.
