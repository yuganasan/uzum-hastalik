# Crop Disease Detection for Vineyards

EEM 463 Introduction to Image Processing, term project (Group 45).
Classifies grapevine leaf photographs as **black rot, esca, healthy or leaf blight** with classical image processing and a linear SVM.

## Setup
Python 3.10 or newer:

```
pip install -r requirements.txt
```

## Try it
A trained model is included:

```
python predict.py examples/esca.jpg
python predict.py examples/black_rot.jpg examples/healthy.jpg
```

The example images are also part of the training data. They only show that the program runs, they do not measure its accuracy.

## Train again
1. Download [GVLiD](https://data.mendeley.com/datasets/wkymf8bhcg/5) and extract the zip, then the `GVLiD.rar` inside it.
2. Give the `DATASET` folder to the script. It cleans the dataset, runs 5-fold cross-validation and writes `model.joblib`.

```
python train.py "C:/path/to/DATASET"
```

## Results on cleaned GVLiD (2046 images)
| | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| Report | 97.9% | 91.7% | 91.7% |
| `train.py` | 98.1% | 92.4% | 92.4% |

The method is the same. Small differences come from how the images are divided into folds.

Black rot and leaf blight leaves are mostly photographed in the hand, esca and healthy ones as a whole canopy. Part of the score therefore reflects photographing style, and accuracy on a new vineyard may be lower.

## Files
| File | Purpose |
|---|---|
| `train.py` | Final model: cleaning, evaluation, training |
| `predict.py` | Prediction for new photographs |
| `uzum_v2.py` | Leaf and lesion segmentation, leaf features. Run directly for the PlantVillage test |
| `gvlid_test.py` | Scene features, duplicate search, comparison of raw and cleaned data |
| `gvlid_kopya_listesi.csv` | Duplicate and conflicting images found in GVLiD |
| `celisen_etiketler.jpg` | Examples of the same photograph under two labels |
| `zotero_references.ris` | References for Zotero |

## Data
Images: GVLiD, Shikalgar et al., Mendeley Data, V5, doi: 10.17632/wkymf8bhcg.5, CC BY 4.0. The images in this repository are resized.
