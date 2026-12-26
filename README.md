# Column Paths

**Keep a reviewed curve on the digital sheet between its vertices.** A sequence of points sampled on papyrus can still take large shortcuts through a fold. Column Paths lifts an ordered 2D trace over a bilinear tifxyz mesh, keeps every original anchor and inserts points only where needed. It also suggests column separators for review when given a registered ink prediction.

[Open the CT profiles](https://ravehorn.github.io/column-paths/#profiles) · [Inspect gap proposals](https://ravehorn.github.io/column-paths/) · [Compare acquisitions](https://ravehorn.github.io/column-paths/#scans) · [Results and controls](RESULTS.md) · [Reproduce](REPRODUCE.md)

![A CT intensity chart along W013. The lower plot shows the distance to the bilinear mesh before and after refining the original chords.](figures/w013-profile.png)

*PHerc. 1667, W013. Blue follows the original chords. Amber follows the refined geometry. Both are projections onto the local normal in the upper panel. The lower chart measures full 3D error. CT intensity never chooses the solution.* [Dataset and changes](SOURCES.md)

## Why it matters

The [intercolumn-gap task](https://scrollprize.org/open_problems/winding_annotations#intercolumnar-gaps) asks for long paths with a strong same-winding prior. A digital surface can curve considerably between two points that both lie on it. The sparse 3D representation should not introduce a new shortcut across that bend. A reviewer can now mark a span, check the CT, and generate a regular point collection whose piecewise-linear geometry stays close to the chosen lift.

| Construction | Points | Paths within 2 native voxels over the entire input curve |
|---|---:|---:|
| Original anchors only | 7,437 | 2 / 49 |
| Equal image arclength | 14,428 | 1 / 49 |
| Uniform subdivisions, keeping anchors | 14,428 | 2 / 49 |
| Mesh-aware, keeping anchors | 14,428 | **49 / 49** |
| Same construction at float32 fit precision | 14,428 | **49 / 49** |

Each control gets exactly the same per-path budget as the refined output. The original anchor-only row is the untreated reference. These are geometric comparisons on four scrolls, including related variants, with a fixed bilinear interpolant. Two native voxels are 4.798 µm on PHerc. 1667. This is a half-voxel at level 2. It says nothing about whether the original surface follows the right physical sheet.

**The consumer matters.** At the [tested Villa revision](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting), normal spacing in the regular unattached view leaves 8,652 points at fit level 2. All 49 chains again exceed tolerance. An [optional patch](REPRODUCE.md#opt-in-fit-experiment) preserves specifically identified inputs. All 49 unselected controls retained exactly their usual coordinates. The test stops at the training view. Model quality and weighting effects remain open.

## Local workflow

Use a fresh Python 3.11 environment with `python -m pip install -r requirements.txt`. The pinned development run used Python 3.9.6. All example commands below run in the repository root. Start with a synthetic sheet so there is no need to download any CT data.

```sh
python quickstart.py sheet
python extract.py propose sheet/test.png sheet --volume synthetic --segment example -o example.review.json
```

Open `docs/index.html` or the [live reviewer](https://ravehorn.github.io/column-paths/), choose **Open local file** and load `example.review.json`. No files are sent to a server. Select a path, move the slider or click the plot. Open the instructions underneath to mark a start and end. The saved JSON keeps all candidate data. The command shown below the plot selects just that range.

The artificial surface is a known single sheet. For this synthetic test use

```sh
python extract.py export example.review.json --keep D01.1:20:80 --level 0 --reviewed -o reviewed.json
```

**On real scans, inspect the entire span against the volume before export.** Check seams, folds, tears, image orientation, registration and volume identity. Remove uncertain endpoints. A consistent mesh, a white band or a high confidence score alone cannot verify winding identity. The public examples are research candidates. None is promoted to a completed human annotation. Use fresh output filenames.

### Bring a trace

If you already have a path, skip detection. Save a small file such as `trace.json` alongside the synthetic sheet.

```json
{"coordinate_space":"DS8 pixel centers","paths":[[[124,82],[167,108],[260,195],[300,185]]]}
```

```sh
python extract.py propose sheet/test.png sheet --traces trace.json --volume synthetic --segment drawn -o drawn.review.json
```

The result is `U01.1`. Paths may turn back in either direction. A packet supports up to 64 paths, 5,000 anchors each and 25,000 in total. Keep consecutive anchors within 512 DS8 pixels. Split larger inputs deliberately. The browser accepts files up to 16 MB. Scripts work without the browser.

For another application the reusable core is `resample.refine(surface, xy, surface.project(xy))`. The returned `position` parameter runs from 0 to the number of input edges. `i+t` interpolates the original UV anchors i and i+1. Use `original_indices` to keep trim boundaries. A failure to validate a continuous lift raises an error.

### Try a real render

Read the [source terms](SOURCES.md) first. The demo requires seven public files, 17.36 MB including labels that the detector never reads.

```sh
python retrieve.py cache demo --download
python extract.py propose cache/t2/w023.jpg cache/geoms/t2/w023 --volume 20251217075048 --segment PHerc1667-w023-t2 -o w023.review.json
```

![W023 published projection and adaptive gap selector shown side by side. Green marks weak reference regions.](figures/w023-methods.png)

*The support filter and choice of seeds explain most of the gap-label improvement. On common rows a straight ablation is almost tied. Seven other positive T2 segments are missed.* [Evaluation](RESULTS.md#finding-possible-gaps)

- **Inputs** — Trusted grayscale 8-bit DS8 image, aligned uncompressed memory-mappable `x.tif`, `y.tif`, `z.tif`, `meta.json` with isotropic tifxyz scale, and matching surface-volume `.zattrs` with source group zero. Keep any `mask.tif` alongside the coordinates. Use a single aligned binary or unsigned mask with zero for missing nodes. The simplified reader rejects other shapes. Supply the precise source volume ID yourself.
- **Convention** — XY is zero-based, right and down. Map DS8 block centers to mesh nodes with `(xy + 0.5) * 8 * scale`. For known mesh-node UV use `uv / (8 * scale) - 0.5`. The reference is bilinear. Other registration or interpolation choices can change the curve. The viewer reports an alternate resize sensitivity.
- **Review** — D, S and U denote dynamic, straight and supplied traces. The suffix after the dot is the contiguous part. Ranges count original anchors from zero, excluding the upper index. Select alternative versions of a seed separately. Missing corners break support, and an unsafe interval can stop a proposal.
- **Output** — The exporter writes `vc_pointcollections_json_version` 1 with native volume UUID, explicit pyramid scale, ordered XYZ and unset `wind_a`. Each contiguous selection becomes a separate nonabsolute collection. Preserve credits on derivatives. Never ingest both coarse and refined versions as separate votes. Later thinning can invalidate the bound.

## Scope and credit

This is an AI-assisted research contribution by [@ravehorn](https://github.com/ravehorn). An OpenAI coding agent designed, implemented and ran these experiments and prepared these descriptions. No human annotation, papyrological reading, community adoption or improvement to a fitted spiral is claimed.

Original software is [MIT](LICENSE). Scan-derived examples, figures and coordinates are for **noncommercial research under CC BY-NC 4.0**. Credit to Angelotti et al., the Vesuvius Challenge, nerln, kimdooo-a, stantheman0128, SharpMeow and Villa contributors. [Data attribution, licenses and prior art](SOURCES.md).
