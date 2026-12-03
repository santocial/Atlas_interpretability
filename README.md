# atlas_interpretability

Region-based SHAP explanations for image classifiers. Each atlas region (e.g. a
FreeSurfer label) is one feature: SHAP blanks out regions, re-runs the model, and
measures how much each region moves the probability of the class you choose.

Works with any PyTorch classifier that returns logits `(batch, n_classes)`, for 2D or 3D images.

## Install

```
pip install -e .                       # the package
pip install -r scripts/requirements.txt  # extra packages for the scripts
```

## The package

| File | What it does |
|---|---|
| `shap_regions.py` | `explain_regions()`: one SHAP value per region |
| `atlas.py` | Label map -> region masks, save/load masks, region-name lookup |
| `plotting.py` | SHAP bar plot + histogram |

```python
from atlas_interpretability import masks_from_label_map, explain_regions

masks = masks_from_label_map(label_map)        # label map aligned with the model input
table, info = explain_regions(model, image, masks, target_class=1)
```

`image` is `(channels, *spatial)`, preprocessed exactly as for the model; `label_map` is `(*spatial)`.

**How "removed" works:** a removed region's voxels are set to `fill_value` (default 0). The
background is a single fully blanked image, so the SHAP values add up to
P(full image) - P(blanked image). `info["additivity_error"]` reports how close they are.
