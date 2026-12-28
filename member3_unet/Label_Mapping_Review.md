# Label mapping correction

## Diagnosis

The numbered category list supplied earlier did not match the actual PNG pixel values. Using that list as a pixel-value legend made roads appear as water, trees appear as bare soil, and mixed background appear as roads. The initial training run consequently used incorrect targets. It was archived outside the active deliverable package and is not the model to use.

## Corrected five-class conversion

| Original pixel value | Interpretation from reviewed examples | Model target |
|---|---|---|
| 1 | Mixed background / unlabelled surfaces | 255, ignored |
| 2 | Buildings | 3 |
| 3 | Roads | 2 |
| 4 | Water | 1 |
| 5 | Bare / barren land | 4 |
| 6 | Vegetation subtype A | 0 |
| 7 | Vegetation subtype B | 0 |

The five model classes remain 0 vegetation, 1 water, 2 roads, 3 buildings and 4 bare soil. Values 6 and 7 were both visually associated with vegetation, so both can be merged without asserting which numeric value represents forest versus agriculture. Their subtype ordering was not independently established.

## Evidence and confidence

Training masks were ranked by the number of pixels belonging to each raw ID. Two high-count patches per ID were displayed beside overlays highlighting that ID. These are documented in `raw_id_examples.json` and the two `figures/raw_label_evidence_*.png` panels. The road, water and vegetation assignments were also checked against the original validation examples that exposed the error.

Examples include:

- Raw 3: `Putrajaya_2-8_x512_y512.png` contains a highway, with the reviewed ID on the road surface.
- Raw 4: `Putrajaya2_8-7_x0_y768.png` contains water.
- Raw 5: `Putrajaya_1-8_x0_y512.png` contains exposed ground with sparse vegetation.
- Raw 6 and 7: reviewed examples contain tree/palm vegetation.
- Raw 1: reviewed examples include mixed parking, construction and other surfaces, rather than a consistent roads class.

This is an evidence-based correction of the five-class grouping, not a claim that the official annotation-export dictionary has been obtained. Small objects, shadows and boundaries can remain inaccurate in the original annotations.

## What changed

- The loader now applies `1->255, 2->3, 3->2, 4->1, 5->4, 6->0, 7->0`.
- The original PNG files were left unchanged.
- Corrected integer target masks were exported under `corrected_masks/train`, `validation` and `test`.
- A new model was trained from scratch, since the old conversion merged water and bare soil and cannot be repaired by merely renaming output channels.
- The notebook, report, palette interpretation and prediction outputs use the corrected conversion.

## What remains unfixed

Raw 1 includes grass and other mixed surfaces. It occupies about 35.1% of training pixels, 40.0% of validation pixels and 31.7% of test pixels. These are ignored pixels, not an additional model category. Assigning them all to green space would mislabel parking, construction and other surfaces. Complete green-space coverage therefore requires Member 2 to review and annotate relevant background regions.

Some original masks contain coarse polygons, missing small objects or regions that extend beyond the visible object. Changing the ID legend does not redraw those polygons. The corrected targets are more consistent in class meaning but should not be treated as perfect ground truth.

The public [DeepEarthMY repository](https://github.com/Shaabanm2018/DeepEarthMY-Dataset) describes category names, but its numbered list is not used as proof of this dataset's pixel-value encoding.
