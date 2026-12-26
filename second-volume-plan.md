# Cross-acquisition check · 26 December 2026

This is a local prospective test after the first study. The detector, outcomes on the 2.399 µm reconstruction and its weak references are known. Prior to this check only metadata, file existence, sizes, headers and checksums from the other acquisition were examined. No second-volume layout prediction or interval outcome was read. Keep results even if inconclusive.

## Register without fitting to writing

Keep all 14 T2 segments from the nerln comparison. Volume A is 20251217075048 (78 keV, 2.399 µm). Volume B is 20260323082859 (59 keV, 1.129 µm, L1 render, mrg20736, July 2026). Compare strains of ink predictions on the same piece of papyrus. Acquisition and model differ. Geometry, physical object and potentially model training material are shared. Neither is truth. No new 3D source frame is exported.

The matching T2 meshes have identical topology. Check node array shape at W018 and W023, identical file sizes for the x component on all 14, equal DS8 canvas extent within a cell, and matching level-0 physical node pitch. B's surface group is 1. Its surface Zarr scale field reads 4.516 µm, inconsistent with the 2.258 µm nominal L1 pixel pitch, so do not feed it into a level-0 exporter. Instead check the shared parameter grid directly. Use A-node = (i_A+0.5) × 8 × scale_A and B-node = (i_B+0.5) × 16 × scale_B. This determines all XY correspondences and is fixed before sampling. The predicted A to B multiplier is 2.399 / 2.258 from the volume catalog and group number.

Use a separate alignment control. Average the ≥135 ink flag and >6 foreground per 8 × 8 DS8 cells in each image. Map cell centers A→B with the fixed grid above. Use bilinear interpolation. On rows and columns three A cells apart, test zero against the four ±13-cell axis shifts in B (about 1.88 mm). Use only locations with ≥90% foreground at all five B positions and A. Require at least 2,000 such cells, zero-shift Pearson correlation above 0.20 and at least 0.05 above the best shifted control before interpreting a comparison on that segment. Do not select a shift. Report all segments.

## Endpoint

Use the three W023 paths matched on identical rows in the A comparison. P is the published projection method, S and D the fixed and dynamic versions of Column Paths. Compute centerline x at each common integer A row, then map each sample into B. In a horizontal strip about each mapped sample measure how much of the observed foreground has value ≥135. Use half-width 0.50 mm measured at 18.064 µm per B image pixel, sampled at the nearest row and center with an equal integer radius rounded to nearest. Exclude an entire triple if any strip extends outside the image or has less than 90% observed foreground. Divide the number of bright samples by foreground count for each row and average across the same retained rows for all arms. Also report the mean count of raw bright samples including all strips in bounds and the omitted denominator. Missing support must never count as a clean observation.

Report by gap and pooled over rows. A positive primary result needs valid registration, ≥200 retained rows in each of at least two gaps, at least 20% lower D occupancy than P pooled and ≥0.01 lower in absolute fraction, improvement in at least two qualifying gaps, and lower pooled D in both sensitivity checks at 0.25 and 1 mm half-width. W018 is context only. Do not interpret D over S as meaningful on this test absent the same conditions. A row is a sampling location, not an independent trial. Report counts if all measurements are tied, empty or heavily clipped.

## Additional descriptive checks

Run the unchanged D and S detectors on all 14 B inputs and count their proposals. Transform B path coordinates to A solely for the A mask comparison. Include every in-bounds integer A row between endpoints. Match A and B tracks using the original 5% width, 50% shorter support rule. Keep the two analyses separate. Do not infer recall, verified continuity, a better spiral fit or new text from these checks.
