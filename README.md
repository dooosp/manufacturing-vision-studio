# Manufacturing Vision Studio

Local-first industrial visual-inspection workbench that binds deterministic
image anomaly evidence to a part, CAD revision, engineering feature, and an
explicit human disposition.

> **Synthetic demo only.** This project is not validated for production,
> safety, metrology, or shop-floor release decisions.

[Open the integrated FreeCAD workflow · 한국어 안내](https://github.com/dooosp/freecad-automation/blob/HEAD/docs/vision-inspection.ko.md)

검사 사진에서 차이가 난 위치를 설계 정보와 연결하고, 검토자가 판정과 이유를 기록하는 합성 이미지 데모입니다.

## When is a visual inspection reliable enough to automate?

On 1,000 upright [M2 camera photographs](#upright-m2-camera-study),
I compared decisions on each screw. **Detections rose from 295 to 357
of 500 defects. False alarms fell from 24 to 8 of 500 good screws.**
Both models sent the same one image to review. The new model still
passed 142 defective screws. I used these test errors to guide the design.

The separate [MVTec AD study](#relief-and-camera-transfer) retained
334 automatic decisions across 353 images. It found 43 of 46 damaged
threads and placed a single point inside 38 annotations. Only this
dataset supports a location check.

## How the demo records evidence

```text
image → anomaly mask → engineering feature → CAD revision
      → human disposition → verified evidence bundle
```

The checked-in journey uses deterministic synthetic fixtures and runs entirely
on the local machine. No account, credential, private dataset, or cloud service
is required.

![Manufacturing Vision Studio inspection workbench](docs/screenshots/workbench-en.png)

## Bounded v0.1 journey

1. Create or open an inspection case for a declared part and CAD revision.
2. Import a normal reference and one or more inspection images.
3. Run the versioned registration and image-difference baseline.
4. Review the image score, binary anomaly mask, and feature mapping.
5. Record `accept`, `reject`, `needs_review`, or `model_error`.
6. Export a deterministic ZIP evidence package.
7. Re-import and independently verify every identity and SHA-256 binding.

Part and revision identity are declared engineering inputs. The software never
guesses them from image appearance, and a model result never releases a
physical part.

## Local setup

Prerequisites:

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Node.js 20 or newer with npm

Install locked Python and web dependencies plus the Chromium test runtime:

```bash
make setup
```

Start both local services with one command:

```bash
make demo
```

Then open `http://127.0.0.1:4173`. Press `Ctrl-C` once to stop both services.

For separate development terminals, run the services directly:

Run the API:

```bash
uv run uvicorn manufacturing_vision_studio.api:create_app \
  --factory --host 127.0.0.1 --port 8000
```

In a second terminal, run the web application:

```bash
npm --prefix web run dev
```

The UI creates a deterministic seeded case when
the local registry is empty. English and Korean are available from the header.

## Validation

```bash
uv run ruff check .
uv run mypy src
uv run pytest
npm --prefix web run check
npm --prefix web run test:e2e
make validate
```

The browser suite starts isolated API and web servers and stores its temporary
registry beneath `tmp/`. Release evidence is generated from the same bounded
synthetic journey; optional public datasets are never a test prerequisite.

### Measured v0.1 synthetic result

The checked-in golden evaluation contains exactly two synthetic inspection
images: one declared nominal and one declared defective. Both preregistered
classifications passed (`TP=1`, `TN=1`, `FP=0`, `FN=0`), and two executions
produced the same deterministic result hash at zero tolerance. This is a **2/2
synthetic regression result**, not a production accuracy claim. Pixel-level IoU
and Dice were not evaluated in this release.

The reviewed case exports 15 payload artifacts plus its manifest and checksum.
The checked-in evidence bundle has SHA-256
`1d492d942aa061e16399f715255760b0a37a8b91eba85cb7b729626ff9e435e7`.
Release artifacts are version-bound: reproduce that exact archive from the
immutable `v0.1.0` tag, not from a later `main`. Current CI locks the published
SHA and requires the original bundle to remain verifiable, importable, and
exportable as the serialization implementation evolves.

- [Schema-valid synthetic evaluation](docs/evaluation/results/v0.1.0-synthetic.json)
- [Verified evidence bundle](docs/releases/v0.1.0/evidence-bundle.zip)
- [Bundle manifest](docs/releases/v0.1.0/bundle-manifest.json)
- [Korean export/verification browser evidence](docs/screenshots/evidence-verified-ko.png)
- [Automated Chromium verification evidence](docs/screenshots/e2e-verified-evidence.png)

## Architecture

```mermaid
flowchart LR
    UI["React / TypeScript workbench"] --> API["Local FastAPI boundary"]
    API --> Registry["SQLite case registry"]
    API --> Core["Deterministic vision core"]
    Core --> Blobs["Content-addressed local artifacts"]
    Registry --> Evidence["Schema-bound evidence exporter"]
    Blobs --> Evidence
    Evidence --> Verify["Fail-closed verifier / re-import"]
    Schemas["Versioned JSON Schemas"] --> Registry
    Schemas --> Evidence
    Human["Explicit human disposition"] --> Registry
```

Core trust boundaries:

- Strict Draft 2020-12 schemas use closed objects and version `1.0.0`.
- Every evidence mutation carries the current case revision in `If-Match`.
- PNG/JPEG input is bounded to 25 MiB, 8192 px per edge, 40 MP, and 64
  inspection images per case.
- Symlinks, non-regular files, unsafe paths, unknown versions, dimensional
  mismatch, incomplete evidence, and hash mismatch fail closed.
- Canonical JSON uses the documented `mvs-canonical-json/v1` profile; the
  project does not make a false RFC 8785/JCS claim.
- Evidence archives are bounded to 64 MiB compressed, 128 MiB uncompressed,
  25 MiB per member, 100 payload entries, and a 100:1 compression ratio.

See [system architecture](docs/architecture/system-architecture.md) and the
[integrity contract](docs/architecture/integrity-and-input-safety.md) for the exact
boundary and hashing rules.

## Data and licensing

The distributable demo is generated from project-owned synthetic recipes. An
optional adapter can inspect a user-supplied local MVTec AD copy, but the data
is not downloaded, committed, redistributed, or required. MVTec AD is governed
by CC BY-NC-SA 4.0 and is treated as a separate non-commercial benchmark.

Read [data and licensing](docs/data/data-and-licensing.md) before using an
external dataset.

## Does registration work on unpaired photographs?

In a [paired benchmark of 353 MVTec AD test images](docs/evaluation/results/real-dataset-benchmark.md),
v2 automatically decided 32 images and sent 321 to review. The benchmark
reports rank metrics on scorable images, calibration failures and missed defects
separately. It also includes the controlled synthetic tests.

## Choosing an inspection model

New cases default to the original v1 inspection. Choose **Run aligned inspection (v2)**
before the first analysis to register rotation, translation and small scale changes.
The API accepts `pipeline_id` set to `aligned-photometric-anomaly` on the analyze
request. The first completed analysis fixes the model for the case. An uncertain
alignment stops the batch for review. With the overlay enabled, v2 shows the
registered inspection. Switch it off to see the original.

The v2 demo flags a mask covering at least 0.1% of the valid overlap. This demo
threshold has no field calibration. For a separate, paired benchmark, read
[the data policy](THIRD_PARTY_DATA.md) and run `uv run mvs-mvtec eval --help`.
Use the acknowledgement flag only after accepting the applicable terms.

```bash
uv run mvs-mvtec eval "$DATA" --categories metal_nut screw grid \
  --acknowledge-noncommercial-license --check-only
uv run mvs-mvtec eval "$DATA" --categories metal_nut screw grid \
  --acknowledge-noncommercial-license --output "$OUT/paired.json"
```

Both directories must be external. Use an existing output directory and a new
filename. The evaluator selects a reference and calibrates on unique train/good
images. It scores test images by the mean of the largest 0.1% of valid residuals.
Compare common decisions alongside coverage, per-class abstentions and review
rates. The cost scenarios exclude manual review costs. A fully deferred category
therefore has zero automatic cost and 100% review. Keep results local pending review.

## Optional registration experiment

The local `mvs-mvtec experiment` command compares the v2 baseline and
`pose-patch-anomaly` 2.1.0. This experiment needs a category and a pool of
normal images. The case API and evidence verifier keep their existing v1/v2
allowlist. No photographs or learned parameters are checked in.

Use a caller-provided external MVTec AD dataset only after accepting
[the non-commercial terms](THIRD_PARTY_DATA.md). Both output files must be
new paths outside the repository and the dataset.

```sh
uv run --frozen mvs-mvtec experiment "$DATA" --categories metal_nut screw grid \
  --phase development --output "$OUT/development.json" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --categories metal_nut screw grid \
  --phase regression --output "$OUT/regression.json" --acknowledge-noncommercial-license
```

- Split pixel-unique training images in file-hash order at 40% and 70%.
  Fit normal patch statistics on the reference pool. Rank six representative
  views by geometry and try up to three. An uncertain orientation goes to review.
  Grid inspection uses the spacing of repeated cells and local phase correction.
- Development crosses single and multiple references with both registration
  methods. Compare **score coverage** to assess registration. The proposed arms
  also change the residual map, so detection differences reflect both changes.
  The two-fold provisional thresholds and generated scratch controls are diagnostic.
- Freeze the candidate before regression. Calibrate from the final normal partition.
  Require at least 40 usable scores per category for the candidate. The baseline
  retains its original calibration protocol. Both models evaluate the same test
  images. Review missing scores and uncalibrated decisions separately.
- Inspect the transition counts and missed defects for previously decided and
  newly accepted images. A low automatic cost can hide high review volume.
  This test set was used previously. A fresh held-out dataset is needed for
  generalization claims.

## Screw inspection experiment

I aligned each screw along its shaft and measured the head, neck, threads
and tip separately. A normal patch library captures surface variation.
Contour distances and comparisons between adjacent thread periods help
detect damage. Four grouped development folds selected the new regional
features with the mean of the highest 0.1% of valid residuals.

I split 320 normal screw views into 128 references, 96 development images
and 96 calibration images. Both versions scored the same 119 defective
and 41 good screws. The nut and grid paths stayed fixed.

| Model and normal calibration percentile | Detected / 119 | Misses | False alarms / 41 | Image AUROC |
| --- | ---: | ---: | ---: | ---: |
| v2.1 at 95 | 3 | 116 | 3 | 0.5774 |
| v2.2 at 95 | 44 | 75 | 1 | 0.9393 |
| v2.1 at 90 | 18 | 101 | 5 | 0.5774 |
| v2.2 at 90 | 86 | 33 | 3 | 0.9393 |

At the primary 95th percentile, v2.2 found 19 tip and 25 thread defects.
It missed all 49 head and neck scratches and lost all three previous
detections. It fell short of the target of 60 detections with no lost
hits and at most two false alarms. The 90th percentile exceeded that
false alarm limit. Neither operating point qualified for adoption.
AUROC measures ranking across thresholds. The test set was used in
earlier experiments. Generalization requires independent evaluation.

Use an external dataset and new external output filenames. Follow
[the data policy](THIRD_PARTY_DATA.md) and pass the acknowledgement
only after accepting the applicable terms.

```sh
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.2 --phase development \
  --categories screw --output "$OUT/dev.json" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.2 --phase regression \
  --categories metal_nut screw grid --output "$OUT/regression.json" \
  --acknowledge-noncommercial-license
```

[Aggregate measurements](docs/evaluation/results/vision-comparison.json)
include transitions, defect types and costs. Source data © 2019 MVTec
Software GmbH, [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Bergmann, Fauser, Sattlegger and Steger, CVPR 2019. No third-party images
are bundled.

## Head and neck scratches

On this reused benchmark v2.2 missed all 49 scratches. Its anomaly mask
overlapped the annotated region in every case. The final image score
averaged the top 0.1% of supported residuals across the whole part.
Even the highest head and neck scores (3.234 and 3.541) stayed below
the normal q95 cutoff of 3.594. The lower q90 caught 24 scratches but
raised false alarms from one to three in 41 good screws.

I kept that q95 rule and added a second check on the aligned head and neck.
It compares local brightness and directional gradient reversals with
normal metal at the same location. It pools the eight strongest patches
per region, then applies a single threshold to their normalized maximum.
New alerts must exceed the largest score on the clean development,
perturbed development and normal calibration controls.

| Primary operating point | v2.2 | v2.3 |
| --- | ---: | ---: |
| Head scratches detected / 24 | 0 | 17 |
| Neck scratches detected / 25 | 0 | 15 |
| Thread and tip defects detected / 70 | 44 | 44 |
| Total detected / 119 | 44 | 76 |
| Misses / 119 | 75 | 43 |
| False alarms / 41 | 1 | 1 |
| Image AUROC on 160 screws | 0.9393 | 0.9664 |
| Automatic decisions across all three categories / 353 | 334 | 334 |

All 32 additional hits had a peak inside the annotated scratch. The
same 19 images went to review. Across the three categories, detections
rose from 129 to 161 of 269 defects with three false alarms. The primary
comparison uses the same 41 good screws. One false alarm in 41 leaves
substantial uncertainty about the rate on new parts.

The reference, development and calibration splits contained 128, 96
and 96 normal screws. Development grouped each source with its two
simulated abrasions and one nuisance view. The combined check localized
115 of 192 simulations with two false alerts on clean views and two on
nuisance views under four-fold evaluation. This is an engineering
regression after inspecting earlier test failures. It is not a blind
estimate of performance on unseen data.

### Lighting sensitivity

Multiplying the original pixel intensities by 0.9 raised false alarms to
19 of 41 in both versions. The extra check added none of these alarms.
I then tested a separate background correction using the median of four
corner patches. The 128 normal reference images set the target at 203
and the acceptance range at 190 to 220 on the 8-bit scale. Correction
preserved all original decisions. On darkened images it reduced false
alarms from 19 to 0 and changed detections from 68 to 73. On images
brightened by 10% it lost 13 detections (87 to 74). This post hoc check
is only in the stress script. It is excluded from the main comparison.
Repeated views reuse the original labels. They cannot increase the
independent sample count. The synthetic demo and case workflow are unchanged.

[Aggregate results and limitations](docs/evaluation/results/vision-scratches.json)
use [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
© 2019 MVTec Software GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Bergmann et al., CVPR 2019. See the [data policy](THIRD_PARTY_DATA.md).
Only run these commands after accepting the applicable terms. Set DATA
to an external local copy and OUT to a separate external directory.
Use new filenames for each run.

```sh
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.3 --phase development \
  --categories screw --output "$OUT/dev23.json" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.3 --phase regression \
  --categories screw metal_nut grid --output "$OUT/regression23.json" \
  --acknowledge-noncommercial-license
uv run --frozen python scripts/scratch_stress.py "$DATA" --acknowledge-noncommercial-license
```

## Lighting and regional inspection

### Where the 43 misses came from

I traced v2.3 decisions to aligned regions and checked the response peaks
against annotations after inference. All 43 misses had some overlap
between an anomaly mask and the defect. Only 27 had the strongest signal
inside the defect, using the scratch peak for head and neck and the
residual peak for the other regions.

| Defect | Missed by v2.3 | Median score / cutoff | Additional image alerts | New peaks on target |
| --- | ---: | ---: | ---: | ---: |
| Head scratch | 7 | 90% | 6 | 5 |
| Neck scratch | 10 | 91% | 8 | 7 |
| Thread side | 12 | 79% | 1 | 0 |
| Thread top | 9 | 71% | 2 | 0 |
| Tip deformation | 5 | 95% | 3 | 3 |

The earlier periodic check required a neighboring turn on each side.
For 15 of the 21 thread misses, less than half the annotated area was
inside that comparison window. Eight had no overlap with it. Other
features still covered most of the metal. The previous tip envelope
excluded 702 of 15,851 defect pixels on the five missed tips.

### Changes and controls

I estimated brightness and a background gradient from four corners.
A dimmed normal development image moved the apparent screw head by
about 29 pixels. I now compare the two endpoint positions before
combining evidence, and repeat registration at normalized brightness
when the displacement exceeds eight pixels.

On the head and neck I pooled sustained streaks over neighboring patches.
The thread and tip check compares tone, local relief and silhouette
against patches from normal screws, including the first and last turns.
The reference pool has 96 examples and 32 scale anchors. Four grouped
folds on 96 development sources favored the wider window. It flagged
253 of 384 simulated defects in the intended region and raised six
alarms in 288 normal or perturbed controls. The narrow window found
247 and raised ten. Each region must exceed its own normal maximum
across development controls and 96 additional calibration views to add
an alert. The legacy threshold stays fixed.

### Regression results

| Primary decision | v2.3 | v2.4 |
| --- | ---: | ---: |
| Defective screws flagged / 119 | 76 | 96 |
| Missed screw defects | 43 | 23 |
| False alarms / 41 good screws | 1 | 1 |
| Decisions / 160 screws | 160 | 160 |
| Screw pixel F1 on common support | 0.293 | 0.420 |
| Decisions across three categories / 353 | 334 | 334 |

All 76 earlier detections and the same 19 review decisions were retained.
The additional check peaked inside the annotation on **15 of 20** new
alerts. The three new thread alerts peaked elsewhere. Eighteen of the 23
remaining misses were thread defects. The image-level gain overstates
the improvement in pinpointing the damaged area.

### Lighting sensitivity on the same 160 screws

Each cell lists defects flagged out of 119 and false alarms out of 41.
All 160 images received an automatic decision in every v2.4 condition.
v2.3 sent two gradient images to review.

| Input | v2.3 hits / false alarms | v2.4 hits / false alarms |
| --- | ---: | ---: |
| Original | 76 / 1 | 96 / 1 |
| 85% brightness | 81 / 26 | 95 / 1 |
| 90% | 68 / 19 | 94 / 0 |
| 95% | 68 / 15 | 94 / 1 |
| 105% | 78 / 0 | 96 / 0 |
| 110% | 87 / 0 | 95 / 0 |
| 115% | 90 / 1 | 93 / 1 |
| Horizontal gradient | 73 / 4 | 96 / 1 |
| Rotation by 5 degrees | 75 / 0 | 95 / 0 |
| Horizontal glare | 76 / 1 | 96 / 1 |
| Vertical glare | 75 / 1 | 98 / 0 |
| Shifted glare | 76 / 0 | 97 / 1 |

The first pass at `bbdc58b` raised six false alarms on horizontal glare.
After observing this failure, I introduced a separate correction for
a broad bright band, keeping every decision threshold fixed. The repeated
horizontal trial had one false alarm. I also tried vertical and shifted
bands. The shifted band produced one false alarm in v2.4 and none in
v2.3. Up to three originally detected defects were lost in individual
perturbations, even when overall counts looked stable.

The three categories reuse earlier test data. I inspected earlier misses
before designing the new features. These repeated views do not establish
performance on an independent lot or camera. The default case workflow
still uses the project’s synthetic demo.

[Aggregate measurements and limitations](docs/evaluation/results/vision-lighting.json)
use [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
© 2019 MVTec Software GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Bergmann et al., CVPR 2019. See the [data policy](THIRD_PARTY_DATA.md).
After accepting those terms, use a separate external dataset and new
output filenames outside the repository.

```sh
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.4 --phase development \
  --categories screw --output "$OUT/dev24.json" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.4 --phase regression \
  --categories screw metal_nut grid --output "$OUT/regression24.json" \
  --acknowledge-noncommercial-license
uv run --frozen python scripts/lighting_stress.py "$DATA" --workers 4 \
  --acknowledge-noncommercial-license
```

## Thread detection and localization

A scratch on a thread can trigger an alert far from the actual damage. I
therefore checked image decisions and one proposed inspection point
separately, in the original camera coordinates.

### Why v2.4 missed 18 cases

The earlier detector averaged evidence over broad patches. Its periodic
check required an adjacent turn on both sides. In 12 of the 18 misses
that check covered less than half the annotation. It had no overlap in
six. Other features still covered the surface. All 18 had some mask
overlap but the thread score never crossed its alert threshold.

Three other images triggered new v2.4 alerts at the wrong location.
The neck won twice and the tip once. In all three, the highest patch
within the thread region landed on the annotation, but the broader
decision picked a different region. This observation motivated the
follow-up. The model receives no defect type or truth mask at inference.

### Method and selection

I used the 66-pixel nominal pitch of this screw profile to match the
groove positions of normal references. A single translation aligns each
reference across the thread. A second comparison checks adjacent turns,
including one-sided matches near the ends. I pool evidence that persists
across neighboring patches and account for local variation on normal
metal. The input needs the same profile and a visible background.

I kept the original 128 reference, 96 development and 96 calibration
images. Four source-grouped folds compared five feature combinations.
The selected one found 161 of 192 synthetic defects, locating 159,
with three false alarms among 288 controls. It uses the original twelve
lighting and rotation probes to calibrate the additional alarm. Five of
the 96 normal calibration images already triggered v2.4. They count as
false alarms but cannot incur an additional one. The new threshold covers
the largest development control and all previously clear calibration
images and variants. Unscorable synthetic controls are counted separately.

### One proposed point per alert

For the comparison I defined the v2.4 point as the residual maximum for
a carried alert and the winning region peak for a context-only alert.
Using the context peak alone would give 13 hits on 46 defects. The residual
maximum alone would give 19. The paired baseline gives 18.
A correct location requires a positive image decision and the proposed
point inside the official mask. A miss earns zero. Pixel F1 measures
mask overlap separately.

| Same test images | v2.4 | v2.5 |
| --- | ---: | ---: |
| Thread side alerts / 23 | 12 | 19 |
| Thread top alerts / 23 | 16 | 19 |
| All thread alerts / 46 | 28 | 38 |
| Located thread defects / 46 | 18 | 29 |
| On target among thread alerts | 18/28 | 29/38 |
| Thread mask F1 on 46 defective images | 0.296 | 0.410 |
| All screw defects flagged / 119 | 96 | 106 |
| False alarms / 41 good screws | 1 | 1 |
| Automatic decisions across three categories / 353 | 334 | 334 |

### What changed after the first run

The first location policy found 26 of 46, losing four previously correct
points. I then preserved the carried locations. For a context-only alert,
the normal patch peak and phase evidence must agree within one pitch
along the shaft. Above normal q95 the detector can point to that patch.
Weaker evidence above the normal median may only move a nearby point,
within one pitch plus the context half-width. After two neck points
moved incorrectly, I required the center to sit inside both
thread regions. One neck scratch still lost its location under four
lighting changes. I then required the entire 13 by 13 pooling window
to fit the shared region before moving an alert. These changes were
made after reviewing results. Alert thresholds, image decisions and
masks stayed fixed across revisions.

On the original images the final rule corrected the three old off-target
alerts and located eight of the ten new detections. It lost no previously
correct points. Eight thread defects were missed and nine other alerts
pointed outside the annotation. These masks can contain several marks.
A point inside the mask does not verify every damaged turn.

Across the original and eleven synthetic changes, both versions made
160 automatic decisions per condition with the same zero or one false
alarm. v2.5 found 104 to 107 of 119 screw defects. On the 46 damaged
threads it found 37 to 39 and located 27 to 30. No previously correct
point was lost against the matched v2.4 view. These are repeated views
of 160 images. The extra comparison costs time. In this local regression
run, screw latency at the 95th percentile rose from 148.9 to 191.3 ms,
excluding training, decoding and the location audit.

With that rule fixed, I tried six further lighting changes. Gains of
92% and 108%, gamma exponents of 0.9 and 1.1, a reversed gradient
and a diagonal gradient gave 36 to 40 alerts and 27 to 31 correct
points on the 46 damaged threads. All six kept the same false alarms
and review counts as their paired baselines. No previous hit or
correct point was lost. The aggregate file includes each transform.
All tests reuse the original parts.

The [aggregates and revision history](docs/evaluation/results/vision-thread.json)
cover a reused diagnostic benchmark. Independent captures are needed.
Source [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
© 2019 MVTec Software GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Bergmann et al., CVPR 2019. See the [data policy](THIRD_PARTY_DATA.md).
After accepting the applicable terms, use a local external copy and
new output filenames in a separate external directory.

```sh
uv run --frozen python scripts/thread_diagnosis.py "$DATA" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.5 --phase development \
  --categories screw --output "$OUT/dev25.json" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.5 --phase regression \
  --categories screw metal_nut grid --output "$OUT/regression25.json" \
  --acknowledge-noncommercial-license
uv run --frozen python scripts/thread_stress.py "$DATA" --workers 4 \
  --acknowledge-noncommercial-license
```

## Relief and camera transfer

A thread can be damaged across consecutive turns. On the original
46 MVTec AD thread defects, v2.5 missed eight and pointed outside the
annotation on another nine. I checked each failure in the original
camera coordinates.

### Why the detector missed or misplaced damage

All eight misses had a partial mask response. Together those masks
covered only 8.46% of the annotated pixels. Scores ranged from 2.212
to 3.837 against an additional alert threshold of 3.9985. The strongest
thread response lay inside the annotation on four of eight. Lowering
the threshold alone would still point elsewhere in the other four.

Seven misplaced alerts inherited an earlier location. Two came from
the new v2.5 thread evidence. Three were within six pixels of the mark.
Five were more than half a pitch away. Peak responses can favor the
boundary of worn metal, a neighboring turn or a different part of the
shaft. The counts describe errors. They cannot prove how each mark
was produced.

### Comparing local material and groove contrast

1. Align the normal references using the v2.5 phase estimate. Use the
   mean and dispersion of the twelve matched surfaces. Subtract broad
   changes in brightness along each row.
2. Measure missing material near the outer crests and the loss of the
   expected dark groove on the face. Four folds grouped by source
   compared seven combinations on 96 development screws. The selected
   pair detected 185 of 192 simulated defects and localized 177, with
   ten false alarms in 1,149 scored control views. Three controls were
   unscorable. The selection score counted each location twice, added
   detections and subtracted five per false alarm.
3. Calibrate the additional alarm using the largest development
   controls and previously clear normal calibration views. Retain
   previous alarms and reviews. Five of 96 original calibration images
   already caused false alarms and remain in the accounting.
4. Propose one point near the local peak by weighting nearby evidence.
   Protect an existing point within half a pitch or with at least half
   of the candidate's strength in its neighborhood. A relocation also
   requires the v2.5 thread signal to exceed its localization threshold.

The first exploratory replay added four alerts, fixed five wrong points
and lost one correct point. I added the half-pitch guard and checked for
consistent evidence on neighboring turns after inspecting those errors.
Those changes are post hoc. The following comparison reuses this benchmark.

| Paired image outcomes | v2.5 | v2.6 |
| --- | ---: | ---: |
| Side detections and correct points / 23 | 19 and 14 | 21 and 18 |
| Top detections and correct points / 23 | 19 and 15 | 22 and 20 |
| Thread detections / 46 | 38 | 43 |
| Alert and one point in the annotation / 46 | 29 | 38 |
| Correct point among thread alerts | 29/38 | 38/43 |
| Thread mask F1 on the 46 damaged images | 0.410 | 0.473 |
| Screw detections / 119 | 106 | 111 |
| False alarms / 41 normal screws | 1 | 1 |
| Automatic decisions / 353 across three categories | 334 | 334 |

Five of eight misses became alerts and three of those were on target.
Six of nine misplaced points were corrected. Three misses and five
off-target alerts remain. On this machine, screw inference p95 rose
from 192.0 to 221.9 ms in the paired run, excluding training, decoding
and scoring against annotations.

### Focus and illumination

The original and 17 prior transformations retained automatic decisions
on all 160 screws per condition. No new false alarm occurred. Every prior
detection and correct point was retained within its matched condition. Detections rose to 42–44 of 46 thread
defects and correct points to 36–39. All these views share the same
underlying images.

Six additional simulations exposed a limit. With Gaussian blur at
sigma 0.8 or 1.6 pixels, including a dimmed 1.6-pixel case, both
versions deferred all 160 images for insufficient focus. The false
alarm rate among automatic normals is undefined there. A five-pixel
horizontal blur deferred 28. In a finer follow-up sweep, sigma 0.55
kept all 160 decisions and sigma 0.65 kept 159. The original focus
threshold of 2.5 was unchanged. The added vignetting and noise probes
retained all 160 decisions.

### A different camera and screw profile

The [M2 BODY photographs](https://data.mendeley.com/datasets/2y6mcsyrpy/2)
show upright screws in a 1024 by 1280 frame. Both MVTec models routed
all 1,000 native test photographs to review at the square-input check.
No direct transfer accuracy can be claimed.

I evaluated a separate supervised baseline on the publisher's original
split. A 160-tree forest uses shaft contours, pitch consistency and
central gradient directions. Of 2,000 training images, 1,600 fit the
model and 400 set a strict vote cutoff of 0.60. Pixel hashes found no
exact overlap with the test set. Physical part identities were unavailable.

| M2 split | Detected / defective | False alerts / good | Reviews |
| --- | ---: | ---: | ---: |
| Calibration | 173/200 | 2/200 | 0 |
| Test | 295/500 | 24/500 | 1 |

The one review was defective. Another 204 defects passed undetected.
The test false alarm rate rose to 4.8% from 1% on calibration. Six
simulations on these test images gave 264–326 detections and 10–26 false
alarms. There are no pixel-level labels for this study. Its results are
kept separate from MVTec AD.

### Reproduce the offline experiments

[Aggregate results](docs/evaluation/results/vision-relief.json) include
all conditions, denominators, sources and limits. See the
[data policy](THIRD_PARTY_DATA.md). Use separately acquired local files.
Set DATA to the MVTec AD root, BODY to the M2 BODY directory and OUT
to an external output directory with unused filenames.

```sh
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.6 --phase development \
  --categories screw --output "$OUT/dev26.json" --acknowledge-noncommercial-license
uv run --frozen mvs-mvtec experiment "$DATA" --candidate v2.6 --phase regression \
  --categories screw metal_nut grid --output "$OUT/reg26.json" \
  --acknowledge-noncommercial-license
uv run --frozen python scripts/relief_stress.py "$DATA" --workers 4 \
  --acknowledge-noncommercial-license
uv run --frozen python scripts/relief_followup.py "$DATA" \
  --acknowledge-noncommercial-license
uv run --frozen python scripts/m2_body_study.py "$BODY" --extra
```

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
© 2019 MVTec Software GmbH, Bergmann et al., CVPR 2019,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Prastio and Indrawan (2026), [M2 screw defect detection dataset, V2](https://doi.org/10.17632/2y6mcsyrpy.2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes consist of local processing, simulated perturbations and
aggregate reporting. Neither dataset is bundled.

## Upright M2 camera study

### Vision v2.7 · Finding defects without deferring more images

The [paired results](docs/evaluation/results/vision-m2.json) cover the
publisher's BODY V2 test split. M2 supplies one label per photograph.
The original MVTec route still declines upright M2 frames. These two
M2 classifiers are separate, supervised offline experiments.

| Same 1,000 original photographs | v2.6 | v2.7 |
| --- | ---: | ---: |
| Automatic decisions | 999 | 999 |
| Detected / 500 defective | 295 (59.0%) | 357 (71.4%) |
| Defects passed as normal | 204 | 142 |
| Defects referred for review | 1 | 1 |
| False alarms / 500 good | 24 (4.8%) | 8 (1.6%) |
| Good screws correctly passed | 476 | 492 |

**What changed for individual screws?** I recovered 76 misses and lost
14 prior detections. I cleared 19 false alarms and introduced three.
The one review stayed in review. Eight other frames lacked a reliable
new measurement and kept the original model's decision.

### Why changing sensitivity was insufficient

The previous model used a 152-row shaft crop and a 29-pixel central
strip. Of 204 misses, 135 received at most 40% defect votes. Reducing
the strict cutoff from 60% to 50% recovered only 32 and added 18 false
alarms. Raising it to 65% reduced false alarms to 15 but cut hits to 273.

I measured how far the original 80 contour features fell outside the
1st to 99th percentile of fitting controls. More than four features
were extreme in 290/295 hits, 96/204 misses, 23/24 false alarms and
154/476 correct passes. Replacing the two sides and centerline features
with fitting-normal medians removed every false alarm but also lost 176
true detections. The model gave similar weight to irregular silhouettes
on good and defective screws.

### Measurement and controls

1. I check the camera roll against six profiles of a fixed fixture. A
   consistent edge allows a small rotation correction. Only image
   coordinates are corrected. The classification vector excludes fixture
   levels, roll estimates, filenames and camera metadata.
2. I estimate the shaft axis and common thread pitch. I compare opposing
   edges and centerline against repeated turns, sample local groove
   directions and measure the tip and the shoulders where the shaft
   meets the head. Replacing shoulder measurements with fitting-normal
   medians alone cancelled **52 of 76 recoveries**. This tests model
   dependence. M2 has no masks to confirm the physical defect site.
3. I preserve the v2.6 split by original RGB digest, sampling every fifth
   sorted digest per class for development controls. There were no exact
   pixel duplicates across 3,000 images. Physical part IDs were unavailable.
   The 1,600 fitting originals and 400 controls stay disjoint across all
   nine views. These include contrast, gamma, two light levels, two blur
   strengths, horizontal motion and sharpening, plus the original.
4. I compared candidate feature sets and view combinations within Train.
   Among four final training combinations, I scored the number of defects
   detected in every control view minus five times the number of good
   originals ever flagged. Nine views scored highest. The selected forest
   used 14,373 measurable fitting views. On 200 good controls I limited
   alerts to 18 of 1,800 views and four distinct originals, with a majority
   floor. **More than 89 of 160 votes** were required. The observed counts
   were 14 alerts on three originals. Those controls also informed model
   selection and cannot estimate performance on a new camera.

### Changes in the camera conditions

On the original and the first 12 simulations, the new model detected
more defects and flagged fewer good screws in each paired comparison.
It found 308 defects in all 13 views, up from 241. At least one false
alarm occurred on 29 distinct good screws, down from 66. Views share
the same originals. I never count them as independent photographs.

| Supplementary simulation | v2.6 hits / false alarms | v2.7 hits / false alarms |
| --- | ---: | ---: |
| 90% light and 1.2 px Gaussian blur | 298 / 15 | 354 / 6 |
| 110% light and 5 px horizontal blur | 264 / 2 | 327 / 3 |
| +3° roll and gamma 1.05 | 271 / 41 | 357 / 12 |
| Warm color balance and JPEG quality 70 | 290 / 22 | 353 / 8 |
| −4° roll and 0.8 px Gaussian blur | 423 / 212 | 358 / 7 |
| +2.5° roll and warm JPEG | 263 / 23 | 361 / 9 |

The first three-degree probe caused 183 false alarms before I added
the fixture check. I then tested two other rolls. With higher brightness
and horizontal motion, false alarms increased from two to three. Under −4° roll and blur,
detections fell from 423 to 358 while false alarms fell from 212 to
seven. Both metrics improved in 16 of the 18 simulations. The
aggregate includes the earlier failure and every final condition.

I also refitted both versions within Train only. I split actual photographs
by the fraction of red-channel pixels at or above 250 in an upper reference
area. I used 952 photos at or below 95% for fitting and calibration, then
checked the other 1,048. Hits rose from 581 to 603 of 707 defects, and
false alerts fell from four to zero of 341 good screws. This split uses
a brightness proxy. Exposure settings were unknown. These counts belong
to a separate experiment and never enter the publisher-test totals.

**Limits.** Test failures informed feature design and roll handling.
All simulated changes reuse known images. A new acquisition session with
identified parts and independent annotations is still needed. High
automatic coverage does not establish production readiness.

### Reproduce v2.7

Keep the publisher's files outside this repository. Set BODY to the
directory containing Train and Test and OUT to an external output folder.

```sh
uv sync --locked --all-groups
uv run --frozen python scripts/m2_transfer_study.py "$BODY" --workers 4 --extended > "$OUT/m2.json"
uv run pytest tests/test_m2_body.py tests/test_m2_transfer.py
```

The command outputs aggregate counts. It does not save pictures, per-frame
scores or fitted weights. The optional extended run includes six mixed
conditions, the Train-only brightness split and feature substitutions.

Prastio and Indrawan (2026), [M2 screw defect detection dataset, V2](https://doi.org/10.17632/2y6mcsyrpy.2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include
local processing, supervised learning, simulated changes and aggregation.
The [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
replay uses the existing v2.6 protocol, © 2019 MVTec Software GmbH,
Bergmann et al., CVPR 2019,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Readiness language

- `DEMO_READY` means the bounded local synthetic workflow, evaluation, tests,
  evidence round trip, and browser checks pass.
- `FIELD_READY` would require representative real site data, process ownership,
  measurement-system studies, operational controls, and accountable approval.

`DEMO_READY` never implies `FIELD_READY`. The release packet records exactly
one evidence-based decision instead of hiding missing validation behind a
generic “production ready” claim.

## Project documents

- [Mission and milestones](PROJECT.md)
- [Product specification](docs/product/product-spec.md)
- [Acceptance criteria](docs/product/readiness-and-acceptance.md)
- [Evaluation plan](docs/evaluation/evaluation-plan.md)
- [Architecture index](docs/architecture/README.md)
- [Security and accessibility review](docs/reviews/SECURITY_ACCESSIBILITY_CHECKLIST.md)
- [Skeptical review](docs/reviews/SKEPTICAL_REVIEW.md)
- [v0.1.0 DEMO_READY release packet](docs/releases/v0.1.0/DEMO_READY.md)

## License

Project code is available under the [MIT License](LICENSE). Dataset licenses
remain separate and must be honored independently.
