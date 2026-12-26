# Evidence from four scrolls

Two questions have different answers. We can make a collection follow its **chosen mesh curve** more faithfully at the same point budget. We cannot tell from that alone that the **physical layer** is correct. The fiber and winding checks below did not show a reliable advantage for the dynamic detector over straight controls.

## Geometry

For one segment in image space write `p(t) = a + t(b − a)`, `0 ≤ t ≤ 1`. The geometric target is `F(p(t))` on the bilinear mesh. The residual is the lift minus the straight chord at that same parameter. It is an upper bound on the nearest-distance error to the curve. It is neither a physical segmentation error nor a posterior confidence.

1. Split a candidate edge at every integer crossing in both mesh axes. Reject a cell with a masked, nonfinite or negative corner, a missing neighbor or an excessive coordinate jump.
2. Within each cell the lift is at most quadratic in t. For residuals at the two ends and middle, call the vectors `r0, r1, rm`. Its three quadratic Bézier control vectors are `r0, 2rm − (r0+r1)/2, r1`. The curve is their convex combination. The largest control norm bounds the whole interval. A loose bound can be tightened by subdivision. An inconclusive interval cannot pass.
3. For an offending edge form candidates at cell boundaries and intermediate locations. Within a quadratic piece the midpoint sag scales with the square of the spacing. Use at least `ceil(sqrt(2 × sag / tolerance))` equal subpieces. Reconnect candidates with a shortest-path calculation on tested shortcuts within an original edge. Never remove an original endpoint. On large intervals the implementation keeps the conservative subdivision to bound allocation. This is not a claim of global optimality.
4. Recheck every final edge after compaction, both in float64 and after casting its endpoints to float32. All calculations use ordinary floating point. This is a geometric bound with numerical checks, not a proof by outward-rounded interval arithmetic. Later changes of interpolation, registration or sampling can invalidate it.

The [geometry plan](resample-plan.md) covered every path in the review bundle. The [consumer check](consumption-plan.md) followed the first result. There are 49 proposals over 14 distinct meshes, with straight and dynamic alternatives, transfers and shared sheet regions. They are strongly dependent. Counts describe a test corpus. The unit is a native volume voxel, so a 2-voxel limit corresponds to 4.798 µm on PHerc. 139 / 1667, 4.8 µm on Paris 4 and 15.82 µm on PHerc. 172.

| Geometric construction | Vertices | Pass | Median observed peak | Worst observed peak | Largest bound |
|---|---:|---:|---:|---:|---:|
| Original | 7,437 | 2 | 26.437 | 40.599 | 40.599 |
| Equal image arclength | 14,428 | 1 | 12.388 | 19.937 | 19.937 |
| Longest average intervals, anchors retained | 14,428 | 2 | 11.142 | 18.021 | 18.021 |
| Mesh-aware, float64 | 14,428 | 49 | 1.977 | 1.990 | 1.999967 |
| Mesh-aware, float32 | 14,428 | 49 | 1.977 | 1.990 | 1.989694 |

Bounds are rounded up where relevant. Peaks here are observed at cell boundaries and midpoints. A separate SciPy interpolator sampled the original and final chords at 32 equal subintervals each, including endpoints, with shared endpoints counted once. It found 47 violations originally and none at **460,177** final positions. Its maxima were 40.4071 and 1.9896. The smaller sampled maximum on the original curves illustrates why checking a few interior points is insufficient. The uniform controls have the exact same number of points as the adaptive output on each path. The anchor-preserving control allocates extra cuts to the edge of greatest image length per current piece, then partitions that edge evenly.

**One correction.** The first version passed at double precision with 14,410 vertices. It missed the limit on one untagged W018 path when cast to float32, reaching 2.0000495. The release reserves 0.01 voxel during construction on all tracks and explicitly checks both representations at the unchanged 2-voxel acceptance threshold. This adds 18 points across the corpus. The final compaction removes 15,089 of the 29,517 preliminary vertices. Both versions are reproducible.

### Transfer to existing paths

The [retrospective external test](external-plan.md) uses all 13 non-margin gap proposals from the separately run projection method and both released Paris 4 XYZ paths. The original transformations matter. For the former, we map through its exact image-to-grid ratios and cross-check anchors against its own bilinear routine. For the latter, we multiply the stored points by four, then look for distinct ordered counterparts on the published UV sequence using the author's zero-phase convention.

- Ten of 13 projection lines have complete anchor correspondence, with maximum discrepancies below 8 × 10⁻¹² native voxels. W031, W034 and W037 fail full correspondence. No bridge is inserted across an unavailable region.
- The ten intact inputs have 612 anchors. Their observed worst errors range from 101.55 to 157.43 native voxels. All ten refined chains pass at both precisions with 3,413 total vertices. Neither of the equally budgeted controls passes on any of the ten. This measures continuous geometry of those input lines. Their intended use can treat them as point samples.
- The Paris 4 discrepancies reach 0.0010032 and 0.0016468 native voxel. Both exceed the deliberately strict 0.001 correspondence limit, so **both are excluded**, even though the differences are physically tiny. The independent Paris 4 direction comparison below uses its own earlier protocol.

### What reaches the fitter

The native C++ ingest/export check uses **synthetic geometry only**, two planar spans and one saddle per level. All 12 round trips retained 1,100 points across levels 0 through 3, with frame, identity, point IDs, coordinates and unset winding annotations intact. Duplicate ingestion and an explicit conflicting volume were rejected at every level.

The subsequent CPU experiment uses real scan-derived chains but in-memory, unattached, unannotated **fixtures**. It loads the pinned coordinate conversion, native regular view and spacing functions. At level 2 the ordinary 16-fit-voxel setting keeps 8,652 of 14,428 points, including 4,278 of 7,437 original anchors. Every resulting chain exceeds the criterion when interpreted as connected geometry. Worst observed deviation is 44.081 native voxels. A generated patch exempts selected, verified geometry from thinning while preserving the original Z-window operation. All 49 come through within tolerance. The 49 unselected, otherwise identical controls match the default arrays exactly. Three Z-window checks and six rejection cases passed.

A denser chain changes how the loss samples evidence. This exercise neither runs the GPU loss nor models attachment to verified patches. No benefit to the optimizer is assumed. The default is sensible for many workloads. Do not change global spacing on mixed runs to reproduce this effect.

## Finding possible gaps

The detector uses pooled bright-ink density with support from both sides of a low-density corridor. It requires repeated separated peaks, a long supported run and a valid substrate. It follows a smooth horizontal displacement through successive rows, with a straight path using the same seeds as a control. Results were fixed on untagged W018 and tested separately on T2 images. The AI agent had seen thumbnails and had segment-level information about label presence. This was an exploratory study, not a blinded human assessment. See [protocol](protocol.md).

**Definitions.** P is the published 2D projection method of kimdooo-a, with the stated 19.192 µm DS8 pitch, 2× work pooling, 1 mm erosion and margin removal. S holds our selected x fixed. D lets it move. Reference maps by nerln label gaps as 3, ink as 1, other whitespace as 2, 4 or 5, unknown as 0 and ignored edges as 6. These weak labels come from the same renders. Unmarked pixels are not negatives.

| Held-out T2, 13 segments | Paths | Path rows | Gap | Ink | Other white | Unknown | Ignored |
|---|---:|---:|---:|---:|---:|---:|---:|
| P | 10 | 29,497 | 6,810 | 156 | 1,416 | 20,895 | 220 |
| S | 3 | 7,056 | 6,901 | 0 | 0 | 155 | 0 |
| D | 3 | 7,740 | 7,450 | 0 | 0 | 290 | 0 |

These are integer row centers between endpoints. W018 is excluded. S and D output only on W023 in this set. They miss seven of eight held-out gap-positive segments. P also finds labeled support on W029 and W037. Our method trades recall for selectivity. Over 5,697 matched W023 rows shared between methods, P, S and D land in reference gap regions 4,245, 5,682 and 5,686 times respectively. The four-row difference between D and S is tiny. Much of the gain is due to finding a supported corridor, abstaining elsewhere and extending its span. Do not treat the rows as independent trials.

The earlier, separate pooled-block metric includes half-block end padding. On W023 D has 7,486 gap rows of 7,794 and S has 6,946 of 7,110. On the common 7,110 rows, D has 6,950 and S 6,946. That convention is kept in `reference.json` and must not be mixed with the external comparison above.

## Second acquisition

![Mapped W013 candidate on two ink predictions from separate acquisitions, shown at matching extents](figures/w013-scans.png)

[Predefined transfer](second-volume-plan.md) uses a shared T2 node grid and the nominal effective pixel ratio 2.399 / 2.258. A metadata ambiguity in the 59 keV surface makes direct XYZ export unsafe. Only the registered 78 keV geometry is used. Thirteen of 14 controls pass. W038 lacks the minimum support. W023 has 43,513 cells, correlation 0.6671 and best displaced control 0.1955. This is another acquisition and a different model of the same sheet. Labels and models may still be dependent.

| Half-width of comparison strip | Common rows retained | P bright fraction | S | D |
|---|---:|---:|---:|---:|
| 0.25 mm | 2,881 | 6.844% | 4.004% | 4.263% |
| **0.50 mm** | **2,859** | **6.513%** | **4.307%** | **4.595%** |
| 1.00 mm | 2,828 | 5.118% | 4.912% | 4.879% |

At the primary width 2,838 matched rows fail the shared 90% substrate condition. Among retained rows the mean bright fraction is about 29% lower for D than P. S performs better than D. The difference shrinks substantially with wider strips. Low ink predictions can occur for reasons other than an intercolumn gap.

Running the frozen detector in the reverse direction supplies an additional W013 candidate. On transfer to the earlier render, 1,656 of 1,824 centers have gap labels, 168 are unknown and none are labeled ink. D has an original 36.68 mm chain and S 34.72 mm. The profile display uses CT sampled along the unrefined chords with 81 normal positions at 9.596 µm spacing. It reports Euclidean offsets separately from the visible normal component. It does not choose an intensity ridge or certify sheet identity.

## Downstream controls and negative results

- **Fibers.** The W023 untagged analysis reads all 32 AFV shards, 645,762 traces. Six local fits using horizontal evidence give 885 held-out vertical runs from 839 IDs. Mean of site median residuals in µm is 79.449 for H alone, 69.236 for H+S and 68.953 for H+D. D improves on S by only 0.41%, below the 5% criterion. With a 20% vertical training subset the corresponding residuals are 60.579, 60.303 and 60.303. These are local projections, not a fitted spiral.
- **Neighboring layers.** [The two-faced check](checks/endpoint.md) supplies 132 eligible recto pairs in the B slab and none in A. All three methods retain at least half the signed separation on those pairs. The closest endpoint is about 0.675 mm from a proposed line. The regional test cannot establish continuity at each sampled vertex.
- **CT.** [Direct sampling](checks/strip-endpoint.md) at 48 common heights yields 17 coincident positions. H-plane normal errors for S and D are 25.461° and 25.436°. A 28.3% secondary own-location tangency improvement disappears under a [resampling sensitivity check](checks/sensitivity.md). For local slopes it changes sign.
- **Winding inference.** On [Paris 4](transfer-plan.md) only the left of two earlier paths is recovered. Of 12,703 historical inference rays in the chosen shard, 640 match the shared span and 130 meet the stricter support rule. Using the fixed transverse axis, median direction agreement for prior, S and D is 0.9690, 0.9650 and 0.9628, with 2, 3 and 3 reversals. These predictions are a comparison, not ground truth. The earlier path scores slightly better.
- **Portability.** Across [31 additional segments](extension-plan.md) from PHerc. 139 and 172, the detector emits eight dynamic and five straight paths on eight segments. The remaining 23 produce none. Those segments have no aligned reference labels in this study.

No part of this evidence establishes a new reading of text, a verified winding, fewer surface jumps on real papyrus or adoption by another researcher. The useful result is a reproducible way to deliver and inspect more faithful geometry.

[Reproduction commands](REPRODUCE.md) · [Data and licenses](SOURCES.md) · [Return to project](README.md)
