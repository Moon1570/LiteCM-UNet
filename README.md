# LiteCM-UNet

Code, notebooks, results and trained weights for **LiteCM-UNet: Coupling Convolution and Selective Scans for Lightweight Skin Lesion Segmentation** (MIDL 2027 submission).

LiteCM-UNet is a 0.409M-parameter CNN-Mamba U-Net. Its encoder block (CMB) and decoder block (CMBA) compose a multi-kernel convolution with a channel-grouped selective scan, and occupy eight of the ten stages.

## Results

Official ISIC 2018 test split (1000 images) and the external PH2 set (200 images). Means over three training runs. GMac at 256x256 includes the selective scan.

| Method | Params | GMac | ISIC 2018 IoU | ISIC 2018 Dice | PH2 IoU | PH2 Dice |
|---|---|---|---|---|---|---|
| UltraLight VM-UNet | 0.049M | 0.074 | 0.7850 | 0.8663 | 0.8366 | 0.9074 |
| MK-UNet | 0.316M | 0.328 | 0.7928 | 0.8723 | 0.8502 | 0.9144 |
| LightM-UNet | 0.381M | 1.631 | 0.7670 | 0.8478 | 0.8301 | 0.9000 |
| CMUNeXt-S | 0.418M | 1.088 | 0.7968 | 0.8728 | 0.8429 | 0.9096 |
| UNeXt | 1.472M | 0.573 | 0.7956 | 0.8723 | 0.8433 | 0.9096 |
| Rolling-UNet-S | 1.783M | 2.119 | 0.7887 | 0.8670 | 0.8531 | 0.9166 |
| Swin-UNet | 27.176M | 7.724 | 0.7370 | 0.8269 | 0.7902 | 0.8739 |
| U-Net | 31.038M | 48.319 | 0.7756 | 0.8545 | 0.8350 | 0.9021 |
| Attention U-Net | 31.389M | 49.428 | 0.7723 | 0.8532 | 0.8152 | 0.8884 |
| **LiteCM-UNet** | 0.409M | 0.706 | 0.8084 | 0.8810 | 0.8676 | 0.9253 |

Per-image scores for every run of every network are in `results/per_image_all_runs.csv`, and the paired tests, difficulty strata and all six metrics are in the other files under `results/`.

## Repository layout

```
notebooks/
  01_litecm_unet/      LiteCM-UNet training on ISIC 2018 (Table 1)
  02_ablation/         attachment (R-M, R-W, Ap-M, Ap-W) and stage-count ablations (Table 2)
  03_baselines/        the nine baselines of Table 1
  04_evaluation/       evaluation of all 30 checkpoints, Wilcoxon tests, difficulty strata, all metrics
  05_ph2_fivefold/     training on PH2 alone with five-fold cross-validation (Table 3) and scan-cost accounting (Appendix C)
  06_figures/          Figure 1 script and the qualitative figure (Figure 3)
results/               CSV outputs of the evaluation notebook
weights/               weights_manifest.csv and download link
```

| Paper item | Notebook |
|---|---|
| LiteCM-UNet (Table 1) | `01_litecm_unet/litecm_unet_isic2018.ipynb` |
| R-M / R-W / Ap-M / Ap-W (Table 2, top) | `02_ablation/attach_replace_scanonly.ipynb`, `attach_replace_wholestage.ipynb`, `attach_append_scanonly.ipynb`, `attach_append_wholestage.ipynb` |
| 2 / 6 / 10 stages (Table 2, bottom) | `02_ablation/stages_2.ipynb`, `stages_6.ipynb`, `stages_10.ipynb` (4 stages is Ap-M, 8 stages is LiteCM-UNet) |
| Baselines (Table 1) | `03_baselines/*.ipynb`, one per network, `RUN_NUMBER` selects the run |
| Table 1, paired tests, appendix tables | `04_evaluation/evaluate_all_runs.ipynb` |
| Table 3, LiteCM-UNet row, and Appendix C | `05_ph2_fivefold/litecm_unet_ph2_fivefold_and_scan_cost.ipynb` |
| Table 3, baselines | `05_ph2_fivefold/baselines_small.ipynb` (UNeXt, CMUNeXt-S, Rolling-UNet-S; it also trains EGE-UNet, MALUNet and a four-stage LiteCM-UNet, which the paper does not report) and `baselines_large.ipynb` (Swin-UNet, LightM-UNet). The notebook for the U-Net and Attention U-Net rows is not yet in this repository. |
| PH2 five-fold runs of MK-UNet and UltraLight VM-UNet (not in the paper) | `05_ph2_fivefold/mkunet.ipynb`, `ultralight_vmunet.ipynb` |
| Figure 1 | `06_figures/fig1_sota_comparison.py` |
| Figure 3 | `06_figures/qualitative_isic2018.ipynb` |

**Training recipes.** Every network trains for 150 epochs, except U-Net run 1, which was set to 100 on the same 150-epoch schedule (its best epoch is 43). MK-UNet and UltraLight VM-UNet use AdamW lr 1e-4, weight decay 1e-4, a constant learning rate and `structure_loss`, in Table 1 and in their PH2 five-fold notebooks. The other baselines use the shared recipe described in their notebooks, and LiteCM-UNet the two-group recipe of Section 3.4. Each notebook sets its recipe in its CONFIG cell (the PH2 overrides are in `PER_MODEL`).

**Notebook names.** The notebooks were renamed for this repository. The LiteCM-UNet and ablation notebooks keep their working name, "MK-UNet × UltraLight PVM Hybrid", in code identifiers such as `apply_pvm_hybrid` and `HYBRID_STAGES`, because the evaluation notebook and the saved checkpoints refer to them. `evaluate_all_runs.ipynb` finds the other notebooks under their repository names when it runs from a clone, or under their original names in a Kaggle bundle.

## Environment

All experiments ran on Kaggle with a single NVIDIA Tesla T4, Python 3.12 and PyTorch 2.10 (CUDA 12). The notebooks install `mamba-ssm` 2.3.2 and `causal-conv1d` 1.6.1 from prebuilt wheels built for that combination, so a newer image needs matching wheels from the [mamba](https://github.com/state-spaces/mamba/releases) and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d/releases) release pages. Other packages: `timm`, `albumentations==1.4.0`, `einops`, `thop`, `monai` (LightM-UNet only).

## Data

- ISIC 2018 Task 1, official split: 2594 training, 100 validation and 1000 test images ([ISIC Challenge](https://challenge.isic-archive.com/data/#2018)).
- PH2: 200 dermoscopy images ([ADDI project](https://www.fc.up.pt/addi/ph2%20database.html)).

Point the dataset paths in each notebook's CONFIG cell to your copies.

## Weights

All 30 checkpoints behind Table 1 (10 networks x 3 runs) are on **[Google Drive](https://drive.google.com/drive/folders/14GFkYAeg2bb2Dg_IAtaSasH-y9qQMyXI?usp=sharing)**. Download the `weights` folder and unpack it at the repository root, so the files sit at `weights/<network>/<network>_run<k>.pth`.

`weights/weights_manifest.csv` lists every file with its ISIC 2018 and PH2 IoU, the epoch selected on the validation split, and the best run of each network. Each file is a dictionary with the weights under `model_state_dict`:

```python
import torch
ckpt = torch.load("weights/litecm_unet/litecm_unet_run3.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
```

The architecture definitions are in the corresponding notebooks.

<!-- Citation: authors to be added.
## Citation

```bibtex
@inproceedings{litecmunet2027,
  title     = {LiteCM-UNet: Coupling Convolution and Selective Scans for Lightweight Skin Lesion Segmentation},
  author    = {AUTHORS},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027}
}
```
-->
