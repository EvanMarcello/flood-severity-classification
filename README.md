# Comparative Evaluation of CNN Architectures for Flood Severity Classification in Indonesian Cities

**Course:** IS794 Deep Learning  
**Class:** E  
**Group:** 06  
**Academic Term:** Odd Semester 2026/2027  
**Study Program:** Information Systems, Universitas Multimedia Nusantara (UMN)

**Authors:** Evan Marcello, William Martin, Kevin Wijaya, Patricia Felisca, and Lovely Sayungki  
**Course Instructor:** Dr. Dinar Ajeng Kristiyanti, S.Kom., M.Kom.  
**Group Leader Email:** `[add group leader email]`

---

## Overview

This project compares four convolutional neural network (CNN) configurations for image-level binary classification of flood-scene severity in Indonesian cities. The target classes are **Mild (Ringan)** and **Severe (Berat)**.

The research team manually assembled a collection of flood photographs from Google searches and publicly accessible online news reports. The related reports were reviewed for contextual information such as event location, year, and reported water depth where available. The latest dataset audit identified 297 image files, of which 286 were matched with metadata and valid severity labels. The final modelling dataset covers 12 Indonesian cities.

The project evaluates a custom CNN trained from scratch and three ImageNet-pretrained architectures: ResNet50, EfficientNetB0, and MobileNetV2. The selected ResNet50 model was saved in Keras format and integrated into a Streamlit prototype.

### Objectives

- Develop a binary image-classification model for Mild and Severe flood scenes.
- Compare a custom CNN with ResNet50, EfficientNetB0, and MobileNetV2.
- Evaluate model performance using class-sensitive metrics and confusion matrices.
- Integrate the selected model into a Streamlit demonstration application.

## Key Features

- Manual collection and metadata matching of flood photographs.
- Binary severity labels: Mild (0) and Severe (1).
- Image preprocessing and augmentation using TensorFlow/Keras.
- Comparison of four CNN configurations.
- Threshold selection using validation-set F0.5.
- Evaluation using accuracy, precision, recall, F1-score, and confusion matrices.
- ResNet50 inference prototype using Streamlit.

## Key Contributions

1. A documented collection and metadata-matching process for flood photographs from 12 Indonesian cities.
2. A comparative evaluation of one custom CNN and three ImageNet-pretrained CNN architectures on the same train, validation, and test partitions.
3. A selected ResNet50 model and an image-classification prototype that returns a Mild/Severe prediction and model score.

## Project Architecture / Research Workflow

The project follows the CRISP-DM workflow:

```mermaid
flowchart LR
    A[Business Understanding<br/>Define flood-severity classification task] -->
    B[Data Understanding<br/>Collect images and inspect metadata] -->
    C[Data Preparation<br/>Match, label, preprocess, and split images] -->
    D[Modeling<br/>Baseline CNN, ResNet50, EfficientNetB0, MobileNetV2] -->
    E[Evaluation<br/>Tune thresholds on validation and evaluate test set] -->
    F[Deployment<br/>ResNet50 Streamlit prototype]
```

### Main Configuration

| Item | Configuration |
|---|---|
| Target variable | Flood severity: Mild / Severe |
| Total matched images | 286 |
| Cities represented | 12 |
| Mild images | 172 (60.14%) |
| Severe images | 114 (39.86%) |
| Training set | 200 images |
| Validation set | 43 images |
| Test set | 43 images |
| Split method | Stratified random split, random state 42 |
| Baseline input size | 128 × 128 pixels |
| Transfer-learning input size | 224 × 224 pixels |
| Main framework | TensorFlow / Keras |

## Installation

### Requirements

- Python environment compatible with the installed TensorFlow release
- TensorFlow / Keras
- NumPy and Pandas
- Matplotlib
- Pillow
- scikit-learn
- openpyxl
- Jupyter Notebook
- Streamlit for the application

### Setup

1. Clone this repository:

   ```bash
   git clone https://github.com/EvanMarcello/flood-severity-classification.git
    
   cd flood-severity-classification
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   ```

   On macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

   On Windows:

   ```bash
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Prepare the image folder as described in [Dataset Preparation](#dataset-preparation).

5. Open the notebook:

   ```bash
   jupyter notebook ProjectDeepLearning.ipynb
   ```

## Dataset Preparation

### Dataset Description

The project metadata workbook is `Dataset_Banjir.xlsx`. It contains 300 metadata rows and four fields:

- `No`
- `Nama File`
- `Kota`
- `Tingkat Banjir`

The notebook matches image files to the workbook using the image filename. The final modelling dataset contains 286 matched images with valid `Ringan` or `Berat` labels. The image collection was manually assembled by the research team from Google searches and publicly accessible online news reports.

### Image Files

The image collection is not included in this repository because of its size. Add the image files to the `images/` folder in the project root. The notebook searches this folder recursively and supports JPG, JPEG, PNG, BMP, and WEBP files. Filenames must match the values in the workbook's `Nama File` column.

Expected layout:

```text
Flood-Severity-Classification/
├── Dataset_Banjir.xlsx
├── images/
│   ├── Bandung/
│   │   └── image_filename.jpg
│   ├── Jakarta/
│   │   └── image_filename.jpg
│   └── ...
└── ProjectDeepLearning.ipynb
```


**Dataset download link:** [Download Complete Flood Image Dataset (OneDrive)](https://1drv.ms/f/c/6373e0b3784d57d4/IgCja4VzOhr1TrurfgfxIbzXAR54Uj3oRNxumqja-vhNMdw?e=tzbz4C)

The collected image dataset consists of 297 images from 12 regions in Indonesia. The final modeling dataset contains 286 matched images with valid Ringan or Berat labels, as recorded in the notebook documentation.


## Training

The notebook contains the data-matching, preprocessing, training, threshold-selection, evaluation, and model-export steps.

### Models

- **Baseline CNN:** custom CNN trained from scratch, input size 128 × 128, Adam optimizer, learning rate 0.001, batch size 32, and up to 15 epochs with callbacks.
- **ResNet50:** ImageNet-pretrained backbone, feature-extraction stage followed by fine-tuning of the top 20 layers; Batch Normalization layers remain frozen.
- **EfficientNetB0:** ImageNet-pretrained backbone using the same transfer-learning workflow.
- **MobileNetV2:** ImageNet-pretrained backbone using the same transfer-learning workflow.

For transfer learning, the notebook uses a maximum of 15 epochs for feature extraction and 10 epochs for fine-tuning. The fine-tuning learning rate is 0.00001. The notebook applies model-specific preprocessing and training-only augmentation.

### Run

After preparing the dataset folders and installing dependencies, run all cells in `ProjectDeepLearning.ipynb` in order. The notebook saves model artifacts and evaluation outputs in the `outputs/` directory.

## Results

The following results are reported for the 43-image test set after selecting each model's decision threshold using the validation set.

| Model | Selected Threshold | Accuracy | Severe Precision | Severe Recall | Severe F1-score |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.48 | 39.53% | 37.84% | 82.35% | 51.85% |
| ResNet50 | 0.55 | **79.07%** | **78.57%** | 64.71% | **70.97%** |
| EfficientNetB0 | ≈0.62 | 72.09% | 69.23% | 52.94% | 60.00% |
| MobileNetV2 | 0.32 | 67.44% | 56.00% | **82.35%** | 66.67% |

**Main finding:** ResNet50 achieved the highest test accuracy and Severe-class F1-score. MobileNetV2 achieved the highest Severe-class recall, with a lower precision and more false-positive predictions.

### Deployment

The selected ResNet50 configuration uses a 224 × 224 input size and a decision threshold of 0.55, with `Berat` as the positive class. The Streamlit prototype accepts a flood image and user-entered location information, preprocesses the image, and displays the predicted class and model score.

**Application URL recorded in the project notebook:** https://flood-classification-app.streamlit.app/  
**Model download link:** `[add shared download link for best_flood_model.keras and deployment configuration]`

The model score should not be interpreted as a calibrated flood-risk probability. The prototype is a research demonstration and has not been validated as a production or field-ready warning system.

## Project Structure

```text
Flood-Severity-Classification/
├── README.md
├── requirements.txt
├── .gitignore
├── Dataset_Banjir.xlsx
├── ProjectDeepLearning.ipynb
├── docs/
│   ├── Research_Report.pdf
│   └── Final_Presentation.pptx
├── images/
│   └── README.md
├── outputs/
│   └── README.md
└── app/
    └── README.md
```

The `images/` folder and model artifacts are maintained outside GitHub when their size exceeds the repository upload limit. Their shared links should be added to this README before final submission.

## Citation

If you use the methods or findings documented in this project, please cite the relevant sources:

1. R. J. Pally and S. Samadi, “Application of image processing and convolutional neural networks for flood image classification and semantic segmentation,” *Environmental Modelling & Software*, vol. 148, Art. no. 105285, 2022. https://doi.org/10.1016/j.envsoft.2021.105285
2. M. Rahnemoonfar et al., “FloodNet: A high resolution aerial imagery dataset for post flood scene understanding,” *IEEE Access*, vol. 9, pp. 89644–89654, 2021. https://doi.org/10.1109/ACCESS.2021.3090981
3. J. Jackson et al., “Flood or non-flooded: A comparative study of state-of-the-art models for flood image classification using the FloodNet dataset with uncertainty offset analysis,” *Water*, vol. 15, no. 5, Art. no. 875, 2023. https://doi.org/10.3390/w15050875
4. L. Wu et al., “Identification of flood depth levels in urban waterlogging disaster caused by rainstorm using a CBAM-improved ResNet50,” *Expert Systems with Applications*, vol. 255, Art. no. 124382, 2024. https://doi.org/10.1016/j.eswa.2024.124382
5. W. Du et al., “An improved ResNet method for urban flooding water depth estimation from social media images,” *Measurement*, vol. 242, Art. no. 116114, 2025. https://doi.org/10.1016/j.measurement.2024.116114
6. K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2016, pp. 770–778. https://doi.org/10.1109/CVPR.2016.90
7. M. Tan and Q. V. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in *Proceedings of the 36th International Conference on Machine Learning*, vol. 97, pp. 6105–6114, 2019. https://proceedings.mlr.press/v97/tan19a.html
8. M. Sandler et al., “MobileNetV2: Inverted residuals and linear bottlenecks,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2018, pp. 4510–4520. https://doi.org/10.1109/CVPR.2018.00474

## Acknowledgments

This project acknowledges the **Big Data Lab** and the **Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**. The research report also acknowledges support from Universitas Multimedia Nusantara.

## Contact

For questions about this project, please contact the group leader: `[add group leader name and email]`.

## License

No separate software license has been specified for this repository. The research report contains its own publication license statement. A repository license should only be added after the project group confirms the intended terms.
