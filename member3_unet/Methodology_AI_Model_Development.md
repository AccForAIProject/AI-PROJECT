# Methodology: AI Model Development

A compact U-Net was implemented to assign one of five land-cover categories to every pixel in a Putrajaya RGB image patch. The model follows the encoder-decoder and skip-connection design introduced by Ronneberger et al. [1]. Its role is to produce segmentation masks for subsequent evaluation and dashboard integration.

## Model architecture

The input is a 3 x 256 x 256 tensor. Four encoder stages use two padded 3 x 3 convolutions with ReLU activations, followed by 2 x 2 max pooling. Their channel counts are 8, 16, 32 and 64. The bottleneck uses 128 channels at 16 x 16 resolution. Four decoder stages use 2 x 2 transposed convolutions, concatenate encoder features at the corresponding resolution, and apply two further 3 x 3 convolutions with ReLU. Decoder widths are 64, 32, 16 and 8 channels. A final 1 x 1 convolution returns five logits per pixel at the original 256 x 256 resolution.

This padded, reduced-width adaptation contains 485,853 trainable parameters and uses random initialization. Its compact width was chosen to make initial training practical on the available CPU. Skip connections allow the decoder to use spatial detail from the encoder; they do not guarantee accurate boundaries without sufficient training and reliable annotations.

![Figure 1. Compact U-Net used in the initial experiment. Dashed arrows indicate feature-map concatenation.](figures/unet_architecture.png)

Figure 1. Compact U-Net used in the initial experiment. Dashed arrows indicate feature-map concatenation.

## Dataset interface and five-class targets

The supplied Putrajaya subset of DeepEarthMY [3] retained its existing split: 1,392 training, 304 validation and 304 test image-mask pairs. Images and masks are 256 x 256 PNG patches. Checks found matching pairs, expected dimensions, and no shared source-image filename groups or byte-identical images across splits. Geographical overlap between differently named source images was not assessed. RGB image values were converted to floating point and divided by 255. Masks were retained as integer labels and were not resized or normalized.

Raw pixel values were reviewed against representative training images rather than inferred from category-list order. The resulting five-class conversion is shown below. Raw IDs 6 and 7 both contained vegetation and were merged; their forest/agriculture subtype order was not independently established. Raw ID 1 contains mixed background surfaces and was assigned ignore index 255, which is excluded from the loss rather than added as a sixth model output.

| Model ID | Project category | Raw ID after visual review |
| --- | --- | --- |
| 0 | Vegetation / Green space | 6 and 7 |
| 1 | Water bodies | 4 |
| 2 | Roads / Impervious surfaces | 3 |
| 3 | Buildings | 2 |
| 4 | Bare soil | 5 |
| 255 (ignored) | Background / mixed surfaces | 1 |

## Initial model training

After reviewing the label conversion, the model was initialized from scratch and trained for three epochs on all training patches using Adam, a learning rate of 0.001 and a batch size of 8. Cross-entropy loss compared the predicted logits with each valid integer target [2]. The loss was averaged over labelled pixels, excluding ignore index 255. No separate softmax operation was applied before cross-entropy. No additional augmentation or pretrained weights were used. Seed 42, deterministic cuDNN settings and the software version were recorded. These settings define an initial baseline and were not selected through a hyperparameter search.

Training ran with PyTorch 2.16.0+cpu on CPU using four computation threads. Each epoch consisted of 174 training batches followed by 38 validation batches. Validation ran without gradient updates, and the checkpoint with the lowest validation cross-entropy was retained. The test images were not used for training, checkpoint selection or prediction export.

| Epoch | Training loss | Validation loss |
| --- | --- | --- |
| 1 | 1.17666 | 0.80982 |
| 2 | 0.84314 | 0.65908 |
| 3 | 0.77781 | 0.74824 |

The retained checkpoint was from epoch 2, with validation cross-entropy 0.65908. These are measured losses against the supplied target encoding, not mIoU, accuracy, precision, recall or F1. Three epochs are insufficient to establish convergence or deployment readiness. Member 4 is responsible for extended training, tuning and final evaluation.

![Figure 2. Measured training and validation losses from the three-epoch initial run.](figures/loss_curve.png)

Figure 2. Measured training and validation losses from the three-epoch initial run.

## Segmentation outputs and handover

Inference selects the largest logit at every pixel and exports a single-channel mask with IDs 0-4. The same predictions are exported as colour maps: vegetation green, water blue, roads grey, buildings red and bare soil brown. The package contains predictions for all 304 validation patches, selected input/prediction overlays, a colour legend, model weights, run settings and loss history. The checkpoint stores the architecture width, class names, palette and label mapping so that downstream code can reload it consistently. Coverage calculations must use the class-ID masks rather than the RGB overlays.

The exported validation maps contained target IDs 0, 2, 3. No validation pixels were predicted as Water, Bare soil. Output presence does not establish segmentation accuracy. Longer training and final evaluation remain Member 4 responsibilities.

## Annotation limitations affecting interpretation

The conversion fixes category interpretation, not the original polygon boundaries or missing objects. Some original patches have coarse boundaries or incomplete labels. Raw ID 1 includes grass as well as parking, construction and other mixed surfaces; assigning all of it to vegetation would create new errors. It occupies approximately 35.1% of training pixels, 40.0% of validation pixels and 31.7% of test pixels. Those pixels are ignored during training. The model still predicts a class there, but those predictions have no supervised validation. Full green-space coverage therefore requires annotation review and re-labelling of relevant background regions.

The original export dictionary has not been obtained. The corrected five-class grouping is supported by direct visual inspection documented in Label_Mapping_Review.md. The source PNGs remain unchanged, and separately exported corrected masks retain ignore index 255.

## References

[1] O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015. https://arxiv.org/abs/1505.04597

[2] PyTorch, "CrossEntropyLoss," API documentation. https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

[3] M. N. Shaaban, "DeepEarthMY Dataset," version v2, Zenodo, 2024. https://doi.org/10.5281/zenodo.14242124
