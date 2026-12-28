# Handover after the label correction

Use the corrected model in `runs/corrected_initial/best_model.pt`. The previous incorrectly mapped model is archived outside the active package and must not be used.

## Member 2

Review `figures/corrected_target_preview.png`, `Label_Mapping_Review.md` and the raw-ID evidence panels. The corrected grouping is 1 ignored, 2 buildings, 3 roads, 4 water, 5 bare soil and 6/7 vegetation. Review mixed background and coarse boundaries for complete coverage labels. Converted masks are provided separately under `corrected_masks/`.

## Member 4

Take the new checkpoint, `unet_pipeline.py`, mapping, notebook, actual run configuration and loss history. Continue with longer training and final evaluation. The checkpoint stores model weights and interpretation metadata, not optimizer/RNG state. The training CLI starts from random weights; explicitly load the checkpoint if initializing further training from it. Do not compare this run's loss directly with the archived run as a performance improvement: their label definitions and ignored-pixel sets differ.

Use the original raw masks with the current loader, or the separately converted masks with evaluation code that expects IDs 0-4 and ignores 255. Do not remap converted masks twice. Keep the test set reserved for final evaluation.

## Member 5

Use the corrected checkpoint, inference command and `predictions/validation/legend.json`. IDs are 0 vegetation, 1 water, 2 roads, 3 buildings and 4 bare soil. Pixel-count calculations use integer prediction masks, not colour maps. Roads and buildings may be combined for the team's impervious definition. Predictions over ignored background are not validated coverage ground truth.
