# Model outputs

The notebook creates model artifacts in this folder, including:

- `best_flood_model.keras`
- `best_model_name.txt`
- `deploy_config.json`
- model checkpoints and evaluation outputs

Large model files should be hosted externally if they exceed GitHub's file-size limit. Add the shared download URL to the root README.


## Main Model Download

The selected model for flood severity classification is ResNet50.

| Information | Details |
|---|---|
| Model name | ResNet50 |
| Model file | best_flood_model.keras |
| File size | 92.1 MB |
| Input image size | 224 × 224 |
| Classification threshold | 0.55 |
| Positive class | Berat |

### Download Model

The trained model is hosted externally because of its file size.

[Download best_flood_model.keras](https://1drv.ms/u/c/6373e0b3784d57d4/IQD51ryJC8xCRpVxDXoVtTMbAaBBuqG2PLDqREV2g5YxCA4?e=f7atFa)

After downloading, place the model file in this directory:

`outputs/best_flood_model.keras`
