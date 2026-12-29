# Crop Disease Detection for Vineyards

Classifies grapevine leaf photographs as **black rot, esca, healthy or leaf blight** with classical image processing and an SVM. Every step can be inspected in a demo window.

Group term project for EEM 463 Introduction to Image Processing, Eskişehir Technical University, Fall 2026.

![Demo window](demo.png)

## What we found
- **The dataset had serious problems.** In the public GVLiD dataset, 1,068 of 3,477 files are exact copies, and 182 image groups carry two different disease labels. After cleaning, 2,046 images remain.
- **On the cleaned images** the model reaches 97.9% accuracy and 91.7% balanced accuracy in grouped 5-fold cross-validation.
- **It does not transfer to new environments yet.** See the table below.

| Accuracy (%) | Tested on GVLiD | Tested on PlantVillage |
|---|---|---|
| **Trained on GVLiD** | 97.9 | 43.2 |
| **Trained on PlantVillage** | 25.6 | 95.4 |

Part of the score also reflects how the photographs were taken: the color of four small image corners alone gives 73.7% accuracy on GVLiD.

## How it works
1. **Leaf mask:** b* channel of L\*a\*b\*, Gaussian 5 × 5, Otsu threshold, closing 9 × 9, opening 5 × 5, largest region. Mean IoU is 0.933 on 509 PlantVillage images.
2. **Lesions:** pixels inside the leaf that are neither green nor glare.
3. **Features:** 55 from the leaf and 152 from the whole photograph (color, lesions, GLCM and LBP texture, symptom maps).
4. **Classifier:** linear SVM with balanced class weights.

## Run the demo
Python 3.10 or newer:

```
pip install -r requirements.txt
python gui.py
```

On Windows you can also double-click `baslat.bat`. The demo has 50 example photographs (32 GVLiD, 18 PlantVillage). The two demo models were trained without them and classify 46 of the 50 correctly. The **Code** tab shows the code behind each step.

From the command line:

```
python predict.py examples/esca.jpg
```

## Train again
1. Download [GVLiD](https://data.mendeley.com/datasets/wkymf8bhcg/5) and extract the zip, then the `GVLiD.rar` inside it.
2. Give the `DATASET` folder to the script. It cleans the dataset, runs cross-validation and writes `model.joblib`.

```
python train.py "C:/path/to/DATASET"
```

`train.py` gives 98.1% accuracy and 92.4% balanced accuracy. The small difference from the values above comes from how the images are divided into folds.

## Files
| File | Purpose |
|---|---|
| `gui.py`, `baslat.bat` | Demo window |
| `demo_gvlid.joblib`, `demo_plantvillage.joblib` | Demo models, trained without the 50 examples |
| `train.py` | Final model: cleaning, evaluation, training |
| `predict.py`, `model.joblib` | Prediction from the command line |
| `uzum_v2.py` | Leaf and lesion segmentation, leaf features |
| `gvlid_test.py` | Whole-photograph features, duplicate search |
| `gvlid_kopya_listesi.csv` | Duplicate and conflicting files found in GVLiD |

## Data
- GVLiD: Shikalgar et al., Mendeley Data, V5, doi: 10.17632/wkymf8bhcg.5, CC BY 4.0. Images in this repository are resized.
- PlantVillage: Hughes and Salathé, arXiv:1511.08060.
