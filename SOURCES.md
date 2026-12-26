# Sources, scope and reuse

## Code versus research data

The original software and documentation are available under the [MIT license](LICENSE). The license grant covers our contributions. It does not relicense other people's datasets. Original inputs stay on their hosts. [files.json](files.json) lists the exact URLs, byte lengths and SHA-256 digests, including upstream revisions where available. Fetch only material you are entitled to use. Check for any additional asset-specific terms before reuse.

**The figures, bundled research examples in `docs/samples.js`, exported examples derived from them and derived data tables include noncommercial material.** Keep the attributions below, the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/) and a description of changes. See the [challenge data terms](https://scrollprize.org/data#licenses). Do not use these materials as commercial training or product data. A local file made from your own data keeps its own terms. Tools and examples are supplied without endorsement by the cited authors.

## Scroll scans and processed surfaces

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge.

The [catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) identifies the volumes. Inputs include public DS8 ink predictions, supporting surface-volume metadata, tifxyz coordinates and selected CT chunks. All coordinates and image charts in the example viewer are derived from these data. Changes include pooling and recoloring ink predictions, applying registration transforms, selecting regions, projecting paths, sampling profiles and axial sections with interpolation, quantizing intensities to 32 levels and marking positions. The charts are illustrations of geometry and predicted ink. No new transcription is included.

| Specimen | Volume | Input and use |
|---|---|---|
| PHerc. 1667 | 20251217075048 | April new_canon renders, untagged and T2, at 2.399 µm native pitch. T2 for layout scores, untagged for fiber and axial tests. [W023 example](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/segments/20240304161941-w023_20240304161941_flatboi/ink-detection/downsampled/PHerc1667-20240304161941-2.399um-0.22m-78keV-volume-20251217075048-t2-20260417190342-new_canon_autoresearch_recipe-tile256-stride128-ds8.jpg) |
| PHerc. 1667 | 20260323082859 | July 59 keV T2 ROI predictions and shared-grid metadata. A second acquisition of the same material. Only first-volume XYZ is exported. |
| PHerc. Paris 4 | 20260411134726 | W116–117, 2.4 µm pitch, Z-dependent axis and [historical winding inference, shard 6](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/winding_inference/shard_6/manifest.json) |
| PHerc. 139 | 20260102150214 | Additional untagged April render sample, 2.399 µm |
| PHerc. 172 | 20261206143101 | Additional November Timesformer sample, 7.91 µm |

For axial sections and profiles see the [masked volume transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/.zattrs). The 54 axial and 259 additional profile chunks use level 2. The adjacent-pair contrast check uses level 0. No full volume is required.

## Additional evidence

- [nerln, PHerc1667 letters](https://github.com/nerln/pherc1667-letters/tree/5c22cd2b89b3c8946c80b4cc3f8eb546205db9a6). Fourteen T2 label images, sampled at predicted centers and reduced to per-cell gap coverage for the viewer. Respect [LICENSE-DATA.md](https://github.com/nerln/pherc1667-letters/blob/5c22cd2b89b3c8946c80b4cc3f8eb546205db9a6/LICENSE-DATA.md) for combined material. [MIT notice](LICENSES/nerln.txt) for their original contributions.
- SharpMeow, [PHerc1667 AFV fibers](https://huggingface.co/datasets/SharpMeow/pherc1667-afv-fibers/tree/72f4a031d032cadb2f5b11c91024325c2383ad51) and [center lines](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/tree/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3). Regional filtering, local planes, angular matching and summary statistics. See the dataset cards for noncommercial terms.
- ScrollPrize, [PHerc1667 two-faced data and schema](https://huggingface.co/buckets/scrollprize/datasets/resolve/pherc1667-two-faced/README.md). The source declares MIT. The analysis uses recto and verso polylines, skips touching contacts and pairs neighboring winding labels in angle and Z. The data are separate from the CT volume.

## Prior methods

- The [open problem](https://scrollprize.org/open_problems/winding_annotations#intercolumnar-gaps) motivates intercolumn constraints. [VC3D SameWrapAnnotationTool](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/volume_viewers/annotation_tools/SameWrapAnnotationTool.cpp#L501-L531) uses scene-space sampling. The equal-budget controls here are independent constructions. The study does not simulate a user's mouse movement.
- [kimdooo-a, ink-same-winding](https://github.com/kimdooo-a/ink-same-winding/tree/c4e106d1ac258d904019224e25cd09d0edc2d210), [MIT notice](LICENSES/kimdooo-a.txt). The pinned code already detects gaps and lifts with bilinear interpolation. This study runs its 2D method and separately checks the bilinear convention. We do not evaluate its line detector, whole export pipeline or patch validators.
- [stantheman0128, vesuvius-layout-constraints](https://github.com/stantheman0128/vesuvius-layout-constraints/tree/b1fa8780628404d58d58d1fdba00765c3e0e91a4), [MIT notice](LICENSES/stantheman0128.txt). W116–117 gap proposals and released XYZ for correspondence and transfer tests. Credit their contributions and retain the underlying scroll data restrictions.
- [ScrollPrize/Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99), [MIT notice](LICENSES/villa.txt). The native object store, the frame transform, spacing and view functions and the [winding-direction convention](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/winding_supervision.py#L48-L79) inform the integration tests. The generated diff includes context from the upstream view. The [tifxyz reader](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/vc_reader/tifxyz.py) supports several conventions. Our proof concerns the specified bilinear geometry only.

The contribution here is to retain anchors and bound the whole lifted polyline across cells, including at the precision and spacing used for regular unattached inputs. The gap hypothesis, mesh interpolation, CT data, ink predictions, source labels and prior layout methods predate this experiment.
