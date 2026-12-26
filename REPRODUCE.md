# Reproducing Column Paths

[Fast synthetic start](README.md#local-workflow) · [Measured outcomes](RESULTS.md) · [Terms and attribution](SOURCES.md)

The Python tools do not require a GPU, account, API key or viewer. Run commands in the repository root with a dedicated cache outside your source data. Review JSON and patch outputs use exclusive creation. Use a new directory for repeats. Benchmark scripts replace the generated score files in the chosen cache.

## Small offline tests

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest -v test_pipeline test_geometry test_spacing
```

The development run used macOS, Python 3.9.6 and the pinned packages. A current Python version supported by those wheels, such as 3.11, is preferable. The 41 tests include exact saddle geometry, a broken interior cell, a mask hole with finite XYZ, a path reversing in Y, analytic corner cutting, float32 collisions, registration, label coordinates, trim ranges and refusal to export unreviewed output. The full data run adds three CT checks. Web review uses a modern browser with `DecompressionStream`. Open `docs/index.html` directly. It needs no package install or server. The site accepts plain JSON as data, never a script from the file picker.

## Full study

First read [SOURCES.md](SOURCES.md). This retrieves **645 files totaling 1,947,432,544 bytes**. Allow several GB of temporary space. A public object may change or disappear. The cache helper requires the expected byte length and digest and never silently replaces a mismatched file. `curl` is used only with `--download`.

```sh
cache=cache
python retrieve.py "$cache" demo paths compare geometry baseline fibers turns ct paris extra second profiles view --plan
python retrieve.py "$cache" demo paths compare geometry baseline fibers turns ct paris extra second profiles view --download
```

Before using `--reviewed-source`, read the downloaded source and the pinned extraction points in `published.py`, `external.py` and `consumption.py`. The 2D routine is from `cache/baseline/projection.py` lines 122–262. The optional external check uses lines 104–119 as well. The CPU test selects only the named frame transform, spacing, annotation normalization, window and regular view definitions from `cache/spiral-fitting`. The commands fail if the required source hashes differ.

```sh
python benchmark.py "$cache" pilot profiles guards paris extra --reviewed-source
python plot_data.py "$cache" "$cache/samples.js"
python audit.py "$cache" "$cache/samples.js"
python spacing.py "$cache" "$cache/samples.js" -o "$cache/spacing.json"
python spacing.py "$cache" "$cache/samples.js" --initial-study -o "$cache/initial.json"
python consumption.py "$cache/spiral-fitting" "$cache" "$cache/samples.js" --reviewed-source -o "$cache/views.json"
python external.py "$cache" --reviewed-source -o "$cache/external.json"
```

The profiles suite includes the published comparison and the second-volume transfer. The guards suite includes the fiber fit, adjacent-pair guards, raw CT checks and sensitivity analysis. The initial-study option reconstructs the original double-only refinement on the identical 2D anchors. The geometric viewer is a derivative presentation. Do not execute arbitrary JavaScript from an unverified source. The offline audit parses the JSON portion of our bundle as data.

```sh
repo="$PWD"
(cd "$cache" && shasum -a 256 -c "$repo/results/replay.sha")
(cd "$cache/checks" && shasum -a 256 -c "$repo/checks/verify.sha")
for f in spacing initial views external paired reference second-score
do
  cmp "$cache/$f.json" "results/$f.json" || break
done
cmp "$cache/transfer/results.json" results/transfer.json
cmp "$cache/samples.js" docs/samples.js
```

Hashes record one environment, not universal bit-level equivalence. Numerical libraries, compression or image codecs may change the last digits or encoded bytes. Investigate differences at the level of individual coordinates and decisions. The [numeric outputs](results) include all successes and misses for the geometry, source correspondence and view tests. The two conventions in `reference.json` and `paired.json` have different endpoints. See [the report](RESULTS.md#finding-possible-gaps).

### Smaller subsets

- `demo` alone supports the W023 example in the README. No labeled data contribute to extraction.
- `demo paths compare geometry` support the `pilot` suite. `demo paths compare baseline` support `published` after source review.
- With `demo paths compare second`, run `python second_volume.py cache --propose w013 -o transfer.review.json` for W013 on the second image lifted into the first scan. This requires the exact paired inputs and a successful registration check.
- `view` alone retrieves four pinned files, 292,719 bytes, enough for the patch experiment below.

## Opt-in fit experiment

The following does not change an installed application. Use **only a separate test fit** and a clean, disposable copy of [Villa 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). Keep existing runs and their configurations unchanged. An exported line that is accurate on disk may lose vertices before reaching the training loss. See the [default](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/config.py#L555-L556), [spacing function](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/spiral_helpers.py#L124-L142), [regular view](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/pcl_views.py#L68-L80) and [shared setting for regular and fiber views](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/object_store_inputs.py#L2184-L2199).

After the synthetic example in the README and source review, generate a diff for exactly the selected range. Fit level and export level are independent. The collection ID is derived from the native, per-range XYZ, segment and volume. Re-exporting the same selection at another pyramid level preserves that identity.

```sh
python retrieve.py cache view --download
python fit_patch.py cache/spiral-fitting example.review.json --mesh sheet --keep D01.1:20:80 --fit-level 2 --reviewed -o local.patch
mkdir trial
cp -R cache/spiral-fitting trial/
(cd trial && git apply --no-index --check ../local.patch)
```

Inspect `local.patch` first. The last command checks applicability only. The diff embeds the selected collection UUIDs and hashes of fit-frame ZYX. It contains no request to a service. Keep any real fit diff with its local experiment. The synthetic example was checked by applying the diff in an isolated test directory and passing 60 points through the resulting CPU view.

For independent experiments use the full supplied geometry and verify the volume and sheet first. `fit_patch.py` checks the mesh hashes, remakes the lift, matches the selected coordinates and reads only the pinned Villa revision. The diff checks identity, frame-dependent coordinates, order and absence of attachment or annotation before the native Z crop. A missing, changed, linked or annotated selection raises an error. The native longest contiguous window still applies and can drop a strip of fewer than two points. Unselected collections and fibers keep their standard sampling. Do not reuse the diff with different inputs, a different level or a resumed fit. The CPU check covers these view operations only. A complete optimizer run, its sampling balance and its effects on other data still require evaluation.

## Optional native format check

Use the unmodified `vc_object_ingest` and `vc_object_export` binaries from the pinned Villa [object store](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_object_store) on the executable search path. The test used a Linux build with tools and adapters enabled and server, linking, Python and CUDA disabled. It creates fresh local stores using synthetic data only.

```sh
python interoperability.py create fixture
sh native.sh fixture
python interoperability.py check fixture
```

Expected result is 12 round trips and 1,100 points. Repeated imports and explicit conflicting volume contexts must fail, once per level. `fixture/repeat-l*.log` and `fixture/frame-l*.log` contain the native rejection reasons. The C++ test and the CPU view test exercise separate interfaces. They are not represented as a full fit.

## Local research records

The sequence was [initial assessment](protocol.md), [Paris 4](transfer-plan.md), [additional scans](extension-plan.md), [neighboring layers](checks/endpoint.md), [CT orientation](checks/strip-endpoint.md), [sensitivity](checks/sensitivity.md), [another acquisition](second-volume-plan.md), [geometry](resample-plan.md), [view and budgets](consumption-plan.md) and [external correspondence](external-plan.md). These are local design records. No preregistration or third-party timestamp is claimed. Follow-ups incorporate results known at the time, as indicated in the individual notes.
