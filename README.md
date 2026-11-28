# Mars Terrain Segmentation with U-Net

A deep learning model that looks at a photo from the Curiosity rover and labels every pixel as **soil, bedrock, sand or big rock**. This kind of terrain map helps a rover avoid ground it could get stuck on.

## Live demo

**[Open the interactive app](https://mars-terrain-segmentation-evdqpbekuc2hcpyb9ipu4x.streamlit.app/)**

Pick an example image or upload your own Mars rover photo, and see the predicted terrain and the share of each class.

![Demo](demo.png)

## Results

Validation set: 300 images, scored with IoU (Intersection over Union), which measures how well the predicted region overlaps the true one.

| Class | IoU |
|---|---|
| Soil | 0.95 |
| Bedrock | 0.95 |
| Sand | 0.90 |
| Big rock | 0.46 |
| **Mean IoU (mIoU)** | **0.815** |

### What the results show
- The three common terrain types are segmented well (IoU 0.90 or higher).
- **Big rock is the weak point.** It is only about 1% of the labeled pixels, and the model ignored it completely for the first 5 training epochs. It started to learn it at epoch 6, and the IoU reached 0.46 by the end.
- The big-rock score is noisy: the validation set contains few rock pixels, so this number can move several points between runs.

### Experiment that did not help
I tried to improve big-rock detection with a class-weighted cross-entropy loss plus Dice loss (25 epochs, fresh model).

| Setup | Best val mIoU |
|---|---|
| Baseline (cross-entropy, 15 epochs) | **0.815** |
| Weighted cross-entropy + Dice (25 epochs) | 0.818 |

The 0.003 difference is much smaller than the epoch-to-epoch swings in the second run (for example mIoU dropped to 0.605 at one epoch and recovered to 0.813 nine epochs later). Big-rock IoU ranged from 0.21 to 0.52 and ended at 0.42. So I treat it as a tie, and the demo uses the simpler, more stable baseline model.

My untested hypothesis: shrinking the images from 1024x1024 to 256x256 leaves small rocks only a few pixels wide, so a higher resolution may help more than a different loss function.

## Dataset

**AI4Mars** (NASA JPL): crowdsourced terrain labels on rover images.

- Official dataset: https://zenodo.org/records/15995036 (about 17.8 GB)
- This project uses the **Hugging Face copy**, which contains the **Curiosity rover images only**: https://huggingface.co/datasets/hassanjbara/AI4MARS
- Labels: 0 = soil, 1 = bedrock, 2 = sand, 3 = big rock, 255 = unlabeled
- About 45% of all pixels are unlabeled (255). These are **ignored** in both the loss and the scores.

## Method

1. **Subset:** 3,000 labeled images, shuffled with a fixed seed. Images were resized from 1024x1024 to 256x256 (bilinear for the photo, nearest-neighbor for the mask so class values are not blended).
2. **Split:** 2,700 training / 300 validation, chosen at random.
3. **Model:** U-Net with an ImageNet-pretrained ResNet34 encoder (`segmentation_models_pytorch`).
4. **Training:** AdamW (learning rate 3e-4, cosine schedule), batch size 16, 15 epochs, mixed precision on a Colab T4 GPU. Augmentation: horizontal flip and random brightness/contrast. Loss: cross-entropy with unlabeled pixels ignored.
5. **Evaluation:** per-class IoU and mIoU from a confusion matrix over all validation pixels, excluding unlabeled ones. The best epoch was chosen by validation mIoU.
6. **Demo:** Streamlit app. The model weights are hosted on Hugging Face and downloaded when the app starts: https://huggingface.co/YOUR-HF-USERNAME/mars-terrain-unet

## Limitations

- **The validation split is random.** Neighboring images in this dataset often show the same terrain, so the validation score is probably higher than the model would get on a new area. The official dataset has a separate expert-labeled test set, which this project does not use.
- The best epoch was picked on the same validation images used for the reported score, so the numbers are slightly optimistic.
- Curiosity images only, at 256x256 resolution. Photos from other rovers or cameras may give poor results.
- The model produces predictions on the rover's own body, because those pixels were unlabeled in training. These predictions are not meaningful.
- Big rock is much weaker than the other classes (IoU 0.46).

## How to run

```bash
git clone https://github.com/Chahla0/mars-terrain-segmentation.git
cd mars-terrain-segmentation
pip install -r requirements.txt
streamlit run app.py
```

To retrain, open the notebook in Google Colab with a GPU runtime and run all cells.

## Tools

Python, PyTorch, segmentation-models-pytorch, albumentations, Hugging Face datasets, Streamlit

## Next steps

- Train at 512x512 to test whether resolution helps big-rock detection
- Evaluate on the official expert-labeled test set
- Add the Opportunity and Spirit rover images from the full dataset
