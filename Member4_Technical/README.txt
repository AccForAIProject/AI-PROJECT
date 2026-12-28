Member 4 | Putrajaya U-Net | Model training, tuning and evaluation
Colab run: https://colab.research.google.com/drive/1tDYggxvBsY2rJUpGMF0I2Zekikft9PK2

01_Code   Member4_Reproduce.ipynb is a clean rerun notebook. It converts loss to float at save time. Run only to retrain, with DeepEarthMY_Putrajaya_Dataset.zip in My Drive. The U-Net definition and mapping come from Member 3.
02_Baseline_validation   Member 4 evaluation of Member 3 predictions. To recompute, run recompute.py from the directory containing the original member3_unet folder.
03_Models   Use D_portable.pt (epoch 19). All four checkpoints contain the best weights for their run, with portable metadata. They omit optimiser state.
04_Training_validation   history.csv contains all 80 epochs. validation.csv compares each run at peak validation mIoU. A uses Adam 0.001 and batch 8. B changes lr to 0.0003. C changes batch to 4. D uses weighted cross-entropy. Seed 42, fixed 20 epochs each.
05_Final_test   D only, 304 patches. Matrix rows are true classes. Columns are predictions. ID 255 excluded. errors.png shows the three highest labelled-pixel error rates. Bare soil recall was zero.

Inference from this folder (replace IMAGE_DIR with your RGB PNG directory)
python 01_Code/unet_pipeline.py predict --checkpoint 03_Models/D_portable.pt --images IMAGE_DIR --out predictions
