<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/327efd0e-7333-49b0-a151-ce2d55428cbf" /># Flood image collection

Place the project image files in this folder before running `ProjectDeepLearning.ipynb`.
The notebook searches recursively and matches filenames against the `Nama File` column in `Dataset_Banjir.xlsx`.
Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.

Do not commit the full image collection to GitHub if it exceeds the repository upload limit. Add the shared download URL to the root README instead.


## Dataset Download

The flood image dataset is hosted externally on OneDrive because of GitHub file size limitations.

### Dataset Information

- Total images: 297
- Number of regions: 12
- Classification classes: Ringan and Berat
- Image labeling: Based on filenames

### Dataset Access

The complete image collection can be accessed through the following link:

[Download Flood Image Dataset (OneDrive)](https://1drv.ms/f/c/6373e0b3784d57d4/IgCja4VzOhr1TrurfgfxIbzXAR54Uj3oRNxumqja-vhNMdw?e=tzbz4C)

### Dataset Preparation

1. Download the complete image dataset.
2. Extract the image folders into the `images/` directory.
3. Ensure filenames match the `Nama File` column in `Dataset_Banjir.xlsx`.
4. Run `ProjectDeepLearning.ipynb` to process the dataset.
