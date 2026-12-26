# Follow-up on existing 2D and 3D paths

After the 49-path study and the five CT examples, test compatibility outside our detector. Use all 13 non-margin PHerc. 1667 T2 gap centerlines returned by the published 2D routine and both Paris 4 paths released with XYZ. This is a retrospective compatibility check. Keep these records out of the main sample.

For the 13, convert the detector coordinates using its own image-to-mesh ratios, at unit XYZ scale. Cross-check anchors against the source bilinear interpolation. Keep invalid cells, rejected gaps and provenance differences explicit. These are our executions of published code, not manually accepted labels or measurements of an author's downstream fit.

For Paris 4, match the actual stored XYZ samples at level 2 to the full 2D paths, using pixel indices × 8 without a half-pixel translation. Require ordered, distinct matches with XYZ discrepancy below 0.001 native voxel. Treat the polyline through these matched positions as the input. Preserve the original spacing as the comparison arm.

Use the same two-voxel limit for all cases. Count every intact, split and rejected line. For intact cases compare the original chords, uniform spacing at matching output budget, uniform additions keeping anchors, and the final chain after float conversion. Do not rank the upstream tools by this check. They target different tasks.
