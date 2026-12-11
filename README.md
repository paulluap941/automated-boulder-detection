# Boulder detection in sub-metre satellite imagery

A trained model that maps boulders in a river automatically. Three instance
segmentation networks were trained on 5655 boulder outlines and their outputs are fused into one.

Every detected boulder comes out as a polygon with an area-equivalent diameter.
The lower limit is 3.5 m, the imagery is 0.33 to 0.47 m per pixel, and the
model was developed and evaluated on 68 km of the Bhote Koshi and the Trishuli
in Rasuwa, Nepal, over five scenes between March 2025 and the outburst flood of
August 2026.

The trained weights are not published here. If you want to use the
model, open an issue and I will share them.

![Detections on two test reaches](image/detektionen.png)

Green: detected and in the reference. Orange: detected, not in the reference.
Red: in the reference, not detected.

## Evaluation

Ten reaches of 1 km were held out from every training set and from every
decision about the fusion rule: 336 tiles with 1016 reference outlines inside
the scored region.

| | value | 95 % interval |
|---|---:|---|
| AP | 0.663 | 0.624 to 0.688 |
| precision | 0.775 | 0.738 to 0.796 |
| recall | 0.821 | 0.790 to 0.845 |
| mean mask IoU | 0.857 | |
| D50 | 4.89 m, reference 4.82 m | |
| D84 | 6.90 m, reference 7.02 m | |

Detection quality increases with boulder size. Cumulative scores from a lower
size threshold upwards:

| threshold | reference | recall | 95 % | detected | precision | 95 % | AP |
|---|---:|---:|---|---:|---:|---|---:|
| 3.5 m | 1016 | 0.821 | 0.790 to 0.845 | 1076 | 0.775 | 0.738 to 0.796 | 0.663 |
| 5 m | 461 | 0.874 | 0.815 to 0.917 | 496 | 0.851 | 0.775 to 0.893 | 0.753 |
| 8 m | 99 | 0.909 | 0.850 to 0.953 | 108 | 0.833 | 0.750 to 0.907 | 0.769 |
| 10 m | 39 | 0.923 | 0.868 to 1.000 | 47 | 0.787 | 0.645 to 0.936 | 0.735 |

From 8 m upwards, 90 of 99 reference boulders are detected and 90 of 108
detections are correct. The pooled figures in the first table are governed by
the band from 3.5 to 5 m, which holds more than half of all objects:

| size | reference | recall | detected | precision |
|---|---:|---:|---:|---:|
| 3.5 to 5 m | 555 | 0.777 | 580 | 0.710 |
| 5 to 6 m | 195 | 0.877 | 227 | 0.850 |
| 6 to 8 m | 167 | 0.850 | 161 | 0.863 |
| 8 to 10 m | 60 | 0.900 | 61 | 0.869 |
| 10 to 15 m | 34 | 0.941 | 41 | 0.829 |
| above 15 m | 5 | 4 of 5 | 6 | 3 of 6 |

Per architecture, on the same reaches:

| architecture | pretrained on | checkpoint | operating point | AP | precision | recall |
|---|---|---|---|---:|---:|---:|
| Cellpose, U-Net encoder | ImageGrains 2.0 | `full_epoch_149` | cellprob -1.0 | 0.614 | 0.766 | 0.756 |
| Cellpose-SAM, ViT-L encoder | ImageGrains 2.0 | `full_epoch_0080` | cellprob -0.5 | 0.610 | 0.703 | 0.822 |
| Mask R-CNN, ResNet-50 FPN | COCO | `model_0014999.pth` | score 0.7 | 0.628 | 0.741 | 0.804 |
| fused | | | two of three, single vote from 10 m | 0.663 | 0.775 | 0.821 |

The three architectures differ by less than 0.02 AP but produce different
errors, and their agreement exceeds each of them individually.

## Limitations and notes

- Objects below 3.5 m are neither trained on nor scored. At the resolutions
  used here, 3.5 m corresponds to 8 to 11 px.
- A ground sampling distance of roughly 0.5 m is required. On visibly blurred
  imagery of the same nominal pixel size, recall falls from 0.93 to 0.40 while
  precision stays above 0.95, so the output degrades into a mapping with a
  higher size floor rather than into a wrong one. This also shows in the test
  reaches: the four that lie entirely in the blurred part of the imagery score
  between 0.42 and 0.81 AP, against 0.62 to 0.71 on the six that carry sharp
  imagery as well.
- Precision on the small boulders is probably higher than measured. The
  reference mapping is not complete between 3.5 and 5 m, so a correct detection
  with no reference outline beneath it is counted as a false positive. Several
  of the objects marked orange in the figure above are boulders that are
  visibly there and were simply not drawn by hand.
- Only the exposed upper surface of a boulder is detected. A buried boulder is
  indistinguishable from one that was transported away.
- Bright boulders are detected more reliably than dark ones. On fresh flood
  deposits precision falls to 0.84, because bright patches of sediment are
  delineated as objects.
- Transfer to other rivers is untested. All training data comes from one
  confined Himalayan channel.

## Installation

Three environments are required: `cellpose 2.x` and `cellpose 4.x` cannot
coexist, and detectron2 needs its own torch build.

```bash
python3 -m venv <name>_env
source <name>_env/bin/activate
pip install -r requirements/<name>.txt
python -m ipykernel install --user --name <name>
```

Detectron2 is not distributed on PyPI and its `setup.py` imports torch, so
build isolation has to be disabled:

```bash
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```

`TRISHULI_DATA` is the folder everything is read from and written to, and
`TRISHULI_RAW` the one holding the scenes. Neither has to be set: without them
the code falls back to `data` and `scenes` next to `config.py`. Applying the
model needs only `TRISHULI_DATA`, and the weights go in like this:

```
$TRISHULI_DATA/
  models/cellpose_unet_full/models/<checkpoint>
  models/cellpose_sam_full/models/<checkpoint>
  models/maskrcnn_full/<checkpoint>.pth
  results/<architecture>_full.json        which checkpoint
  results/thresholds_<architecture>.json  which operating point
```

The second cell of `05_apply_model` creates the two folders and reports what it
finds:

```
TRISHULI_DATA: /home/you/data
  cellpose_unet: found    .../models/cellpose_unet_full/models/full_epoch_149
  cellpose_sam:  MISSING  .../models/cellpose_sam_full/models/full_epoch_0080
  maskrcnn:      no run file in .../results
```

## Usage

Notebooks `01` to `04` document how the model was built. They expect the
scenes, the corridor polygons and the river axis of this project, so they
cannot be run on anything else and are there to be read.

**`05_apply_model` is the one to run.** It takes an orthophoto, runs the three
architectures over it, applies the fusion rule and writes one polygon per
boulder with its diameter. Step by step:

1. Install the three environments as above and register their kernels.
2. Put the weights under `$TRISHULI_DATA`, in the layout given above. The
   second cell of the notebook creates the folders and reports what it finds.
3. Open `05_apply_model` in any of the three kernels and fill in the first
   cell: the path to your image, optionally a polygon of the river bed, and
   the three interpreters.
4. Run it. The three architectures go one after another, each in its own
   process, and tiles already on disk are skipped, so the run can be
   interrupted and started again.
5. What comes out is `<image>_predictions/boulders_<image>.gpkg`, one polygon
   per boulder with its diameter in metres, next to the label rasters the
   three architectures wrote.

The notebook calls `predict.py` once per architecture, because the three cannot
be installed together. The same thing from the shell:

```bash
python predict.py image.tif cellpose_unet --mask river.gpkg
python predict.py image.tif cellpose_sam  --mask river.gpkg
python predict.py image.tif maskrcnn      --mask river.gpkg
```

`--mask` is optional. The models were trained on river bed only, so without a
mask they also draw on slopes and fields, and the run takes longer because the
whole image is processed. A rough polygon around the bed is enough.

The image is resampled to 0.125 m/px internally, which is the resolution the
models were trained at. A geographic image is warped into its UTM zone first.
Training the models again from scratch is `train_full.py`, one call per
architecture.

## Data used here

| scene | resolution | corridor | outlines | D50 | largest | reference from |
|---|---:|---:|---:|---:|---:|---|
| mar | 0.327 m/px | 2.22 km² | 1192 | 4.64 m | 25.7 m | manual mapping |
| nov | 0.466 m/px | 2.33 km² | 1178 | 4.64 m | 21.9 m | manual mapping |
| feb | 0.352 m/px | 2.32 km² | 791 | 4.89 m | 21.4 m | manual mapping |
| vantor_pre | 0.455 m/px | 4.29 km² | 1479 | 5.58 m | 36.3 m | model output, checked |
| vantor_post | 0.355 m/px | 10.59 km² | 1015 | 4.96 m | 30.8 m | model output, checked |

The imagery is commercial and is not redistributed here.

The three earlier scenes were mapped manually. A fully automatic run of
OrthoSAM reached a precision of 0.15 on them, consistent with its published
detection limit of 30 px against boulders of 7.5 to 11 px. Prompting it by hand
raised the share of usable outlines to between 0.72 and 0.84, but every outline
still had to be inspected.

The two Vantor scenes were not mapped independently. An earlier model trained
on the three earlier scenes was applied to them, and every proposed object was
inspected along 68 km of river, with false positives removed and missed
boulders added. This matters for the evaluation above, because four of the ten
test reaches lie on ground that only these two scenes cover.

Retraining on all five scenes raised the pool to 5970 crop positions from 3740,
and to 301 reference outlines above 10 m from 80. On the one kilometre withheld
by both trainings, 37 tiles with 115 outlines, the difference is not
significant: AP 0.603 against 0.566, with a 95 % interval on the difference
that includes zero. `compare_stages.py` reproduces that comparison.

## Repository layout

```
config.py          paths and parameters
splits.json        the frozen split: test reaches and folds
common/            no torch dependency, runs in every environment
  tiles.py         tiling, label rasters, corridor masks
  crops.py         training crops from the tile archive
  splits.py        test reaches and folds along the river
  station.py       river kilometre of a point
  labels.py        Vantor reference from model output and hand check
  combine.py       fusion across architectures
  evaluate.py      matching, AP, grain size
  predictions.py   storage and rendering of predicted masks
  geo.py           coordinate helpers
  vantor.py        the Vantor scenes and their corridor
  folds.py         earlier splitting scheme
  offset.py        co-registration of the corridor polygons
requirements/      one file per environment
image/             figures written by bilder.py

01_prepare_data    reference outlines, kilometrage, split, tile archive
02_cellpose_unet   four folds, operating point, predicted masks
02b_cellpose_sam   the same with the ViT encoder
03_maskrcnn        the same from COCO
04_combine         fusion rule, size gate, test reaches
05_apply_model     the trained model over an orthophoto of your own
predict.py         one architecture over any image, called by 05
train_full.py      final model per architecture
compare_stages.py  earlier models on the tiles of the current split
schwellen.py       cumulative scores from a size threshold
bilder.py          split and tile figures
```

## Definitions

**AP** is TP / (TP + FP + FN) at an IoU above 0.5 and a single operating point,
following ImageGrains.

**Intervals** are 95 % percentile intervals from 2000 bootstrap draws over the
ten test reaches. The reach is the resampling unit, since tiles within a reach
share a stretch of river, a scene and a mapping session.

**Scoring** is performed on whole tiles rather than on crops, matching
deployment. Only objects whose centroid falls inside the corridor and inside
the inner region of a tile are counted.

**Diameter** is the area-equivalent diameter of the outline, measured on the
exposed upper surface of the boulder.

## My project report:
https://up-rs-esp.github.io/PaulSchrepel_Internship/

## Pretrained weights and software

Both Cellpose models are initialised from the ImageGrains 2.0 release, Cellpose
retrained on more than 29000 manually delineated grains in gravel bars and
proglacial deposits. Mask R-CNN starts from the COCO weights of the detectron2
model zoo; initialising it from boulder-specific weights instead was tested and
produced no measurable difference.

Chan, W., Rheinwalt, A. and Bookhagen, B. (2026): OrthoSAM. Earth Surface
Dynamics 14, 391-416.

He, K., Gkioxari, G., Dollar, P. and Girshick, R. (2017): Mask R-CNN. IEEE
International Conference on Computer Vision, 2980-2988.

Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., Xiao,
T., Whitehead, S., Berg, A. C., Lo, W.-Y., Dollar, P. and Girshick, R. (2023):
Segment Anything. IEEE International Conference on Computer Vision.

Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollar,
P. and Zitnick, C. L. (2014): Microsoft COCO: common objects in context.
European Conference on Computer Vision, 740-755.

Mair, D. et al. (2024): ImageGrains: deep learning based image segmentation for
grain size analysis. [doi:10.5281/zenodo.15728186](https://doi.org/10.5281/zenodo.15728186).

Stringer, C., Wang, T., Michaelos, M. and Pachitariu, M. (2021): Cellpose: a
generalist algorithm for cellular segmentation. Nature Methods 18, 100-106.

Stringer, C. and Pachitariu, M. (2025): Cellpose-SAM: superhuman generalization
for cellular segmentation.

Wu, Y., Kirillov, A., Massa, F., Lo, W.-Y. and Girshick, R. (2019): Detectron2.
https://github.com/facebookresearch/detectron2
