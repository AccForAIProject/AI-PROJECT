# Member 3: corrected five-class U-Net

The category conversion has been corrected after reviewing the raw mask values against RGB images. The earlier category-list order did not match the mask pixel encoding. The previous model and misleading prediction maps are excluded from this package.

## Open these first

- `figures/corrected_target_preview.png`: before/after comparison showing the mapping fix.
- `figures/validation_examples.png`: predictions from the newly trained model.
- `Member3_Report_Section.pdf`: updated report section with the actual corrected run.
- `Label_Mapping_Review.md`: evidence and remaining annotation limitations.
- `Member3_UNet_Colab.ipynb`: self-contained code and instructions.

## Corrected mapping

| Raw pixel ID | Corrected meaning / grouping | Target ID |
|---|---|---|
| 1 | Mixed background | 255, ignored |
| 2 | Buildings | 3 |
| 3 | Roads | 2 |
| 4 | Water | 1 |
| 5 | Bare soil | 4 |
| 6 and 7 | Vegetation | 0 |

Both 6 and 7 visibly contain vegetation. Their original forest/agriculture subtype ordering was not independently established, but both map to the project's vegetation class. The official annotation-export dictionary has not been obtained; the corrected grouping is based on direct image/raw-ID review, with evidence in the package.

## Completed corrected run

- Retrained from scratch for **3 epochs**, using all **1,392 training** and **304 validation** pairs.
- Compact padded U-Net: base width 8, encoder widths 8/16/32/64, bottleneck 128, four skip-connected decoder stages and a five-logit output. **485,853 parameters**.
- Adam, learning rate 0.001, batch size 8, seed 42, no additional augmentation or pretrained weights.
- RGB divided by 255 once; integer masks remapped by the loader; ignored pixels excluded from cross-entropy.
- Best checkpoint: **epoch 2**, validation loss **0.65908**. This is not accuracy.
- CPU runtime: PyTorch 2.16.0+cpu, four computation threads. Recorded epoch time totals about 7.5 minutes.
- **304 validation predictions** exported. Observed predicted IDs: [0, 2, 3]. Appearance of an ID does not establish correct classification.
- Classes absent from validation predictions: ['Water', 'Bare soil'].
- Test data was not used for training, checkpoint selection or prediction export.

The model is an initial baseline. Member 4 owns longer training, tuning and final mIoU, precision, recall, F1 and pixel accuracy.

## Use the files correctly

`runs/corrected_initial/best_model.pt` contains the new weights, architecture width, class order, palette, normalization and mapping. `history.csv`, `run_config.json` and `training_summary.json` record the actual run.

`predictions/validation/class_ids/` contains predicted integer masks. `color_maps/` and `previews/` are visualization products. Calculate any pixel counts from the integer masks, not overlays.

`corrected_masks/train`, `validation` and `test` contain all 2,000 converted **annotation** masks. These preserve the original shapes and omissions and use 255 for ignored background. They are different from model predictions.

**The training loader expects the original raw-ID dataset. Do not feed the already converted masks through the raw-ID remapping a second time.** Original dataset files were not modified.

## Run locally

From this package folder, install the requirements in your environment:

```powershell
python -m pip install -r requirements.txt
python unet_pipeline.py smoke
python unet_pipeline.py predict --checkpoint runs/corrected_initial/best_model.pt --images "C:/Users/aqili/Downloads/DeepEarthMY_Putrajaya_Dataset/DeepEarthMY_Putrajaya_Dataset/validation/images" --out predictions/new_validation
```

To reproduce a separate initial experiment, choose a new output folder:

```powershell
python unet_pipeline.py train --data "C:/Users/aqili/Downloads/DeepEarthMY_Putrajaya_Dataset/DeepEarthMY_Putrajaya_Dataset" --mapping mapping.json --out runs/new_baseline --epochs 3 --batch-size 8 --base 8 --threads 4
```

The notebook can be run in Colab after changing its dataset path. It embeds the corrected Python implementation and mapping. Its recorded local results are labelled as local measurements, not as an executed Colab session.

## Remaining annotation issues

Mixed background (raw 1) includes grass, parking, construction and other surfaces. It accounts for approximately 35.1% of training pixels, 40.0% of validation pixels and 31.7% of test pixels. Ignoring it prevents arbitrary class assignment, but leaves incomplete supervision for total green-space coverage. Original boundaries can also be coarse or incomplete. Member 2 should review those annotations; this mapping fix does not redraw polygons or make the targets perfect ground truth.

See `Handover_Guide.md` and `Member3_Explain_Model.md` for your presentation and team handover. The full group's ten-reference requirement still applies to the complete report.
