# Explaining your Member 3 work

## Your role

You turn Member 2's prepared image/mask pairs into a model that predicts a land-cover label for each pixel. Member 4 later improves and evaluates that model, and Member 5 uses its output in the dashboard.

## A short presentation script

"My part is U-Net model development. The model receives a 256 by 256 RGB satellite-image patch. Its encoder learns image features while reducing the spatial size. The bottleneck contains the most compressed representation. The decoder increases the resolution back to the original size. Skip connections bring information from the encoder directly into the decoder so that it can recover spatial details.

"The final layer produces five scores for each pixel: vegetation, water, roads, buildings and bare soil. We reviewed the raw mask IDs against the images and corrected the conversion. Raw IDs 6 and 7 are merged into vegetation. Background is excluded from the training loss. During training, the predicted scores are compared with the masks using cross-entropy loss, and Adam updates the model weights. We save the checkpoint with the lowest validation loss.

"This initial implementation produces class-ID masks and colour-coded segmentation maps. We hand the checkpoint, configuration and training history to Member 4 for further training and evaluation. The initial model is a baseline; the maps still need inspection, with attention to ignored background and coarse original annotation boundaries."

## Questions you may be asked

**What is semantic segmentation?** Assigning a category to every pixel. It identifies both the type of land cover and its position in the image.

**Why five outputs?** Each pixel has five class scores, corresponding to the five categories in the project slides. The class with the largest score becomes the prediction.

**Why merge the two vegetation labels?** Both are grouped into the project's vegetation category under the team's definition. This is a label conversion, not an extra neural-network layer.

**Why are the target IDs 0-4 instead of 1-5?** The class-index format used by PyTorch cross-entropy starts at zero. These numbers are codes, not class rankings.

**What happens to background?** Raw ID 1 is converted to ignore index 255 after raw-mask review. It contributes no training loss. The model still predicts one of the five classes there; it does not have a background detector.

**What do encoder and decoder mean?** The encoder extracts features at smaller spatial sizes. The decoder builds a prediction at the original spatial size using those features.

**What are skip connections?** Links that concatenate encoder feature maps with decoder feature maps at the same resolution. They help the decoder use spatial information from earlier layers.

**What is an epoch?** One full pass through the training dataset.

**What is loss?** A number used to train the model. Lower cross-entropy means the scores fit the supplied labels better. It is not accuracy, and it cannot establish whether the class-ID legend is correct.

**What is a checkpoint?** A saved set of model weights together with metadata needed to reload the model and interpret its output.

**Why validation rather than test data?** Validation guides checkpoint selection. The test set is reserved for Member 4's final evaluation.

**Is this the exact original U-Net?** It follows the U-shaped encoder/decoder and skip-connection design. It uses padded convolutions and a smaller channel width so that the initial experiment is practical on the available CPU.

**Can these maps prove a place absorbs rainwater?** No. They identify land-cover categories. Infiltration and flood assessment require additional data and analysis.

## Before the final group submission

The numeric conversion has been corrected and the model retrained. Review remaining coarse polygons and mixed background with Member 2 before presenting coverage measurements. Let Member 4 report the actual mIoU, precision, recall, F1 and pixel accuracy. Do not describe initial loss values as those metrics.
