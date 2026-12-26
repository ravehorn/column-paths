# Scope of a post hoc sensitivity check

The initial CT angle scores are already known. D and S had nearly identical H plane errors and showed different own-location secant tangency. The following supplemental checks are restricted to the same 48 heights and existing cached measurements. They cannot establish independent confirmation.

1. Common gradient control. Keep the same original 8-station directions. At each height average the acute tangent-plane errors against both S and D CT normals. This equalizes the observed gradients. Distinct sampling sites may lie on curved regions with different local orientations, so it only tests dependence on the sampled normals.
2. Derivative control. Keep the original positions and gradients, replace the wide 8-station secant by the exact piecewise-linear XYZ slope on the finer source polyline between the neighboring original vertices bracketing the station in Z. At an interior knot average the two adjacent slopes. At an edge use the one available slope. Require reconstructed station positions to match the stored values. Score at own and common gradients. Curvature can cause a discrepancy between the fitted 8-station input and the original source path.

Keep all sites and the mean of per-site medians. Report the full 2×2 table with per-slab direction and no new gate. Do not select any of the four estimates for a new headline. If results diverge, avoid claims that tangency gains generalize beyond the exact strip representation.
