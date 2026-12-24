# Asymmetric Collaborative Distillation for Asymmetric Image Retrieval

Official implementation of [Asymmetric Collaborative Distillation for Asymmetric Image Retrieval](https://openaccess.thecvf.com/content/CVPR2026F/html/Xie_Asymmetric_Collaborative_Distillation_for_Asymmetric_Image_Retrieval_CVPRF_2026_paper.html) (CVPR 2026 Findings).

ACD builds on [AIR-Distiller](https://github.com/SCY-X/D3still). It trains the gallery network while keeping the query network frozen. We initialize the query network with weights released by AIR-Distiller or trained using its original framework.

## Errata

We miscalculated several performance gains and averages in the paper. We sincerely apologize for these errors and the confusion they caused.

**1. Performance gains.** We recalculated each gain in percentage points by subtracting the published baseline score from the corresponding ACD score. We averaged the gains across all seven methods before rounding.

<details>
<summary>View corrected gains and averages</summary>

| Location | Method | Dataset | Metric | Reported | Corrected |
|:---|:---|:---|:---|---:|---:|
| Table 1 | CSD | CUB-200-2011 | ΔmAP | +1.38 | **+1.27** |
| Table 1 | CSD | SOP | ΔR1 | +4.08 | **+4.05** |
| Table 1 | ROP | In-Shop | ΔR1 | +2.59 | **+3.39** |
| Table 2 | UGD | In-Shop | ΔmAP | +1.00 | **+2.34** |
| Table 2 | UGD | In-Shop | ΔR1 | +2.22 | **+3.92** |
| Table 2 | UGD | SOP | ΔmAP | +2.67 | **+3.48** |
| Table 2 | UGD | SOP | ΔR1 | +4.84 | **+5.29** |
| Table 5, setting 2 | UGD | MSMT17 | ΔR1 | +0.47 | **−0.47** |
| Abstract & Sec. 1 | Mean (Table 1) | SOP | ΔmAP | +2.25 | **+2.75** |
| Abstract & Sec. 1 | Mean (Table 1) | SOP | ΔR1 | +3.78 | **+4.10** |
| Sec. 4.3 | Mean (Table 5, setting 1) | MSMT17 | ΔR1 | +1.85 | **+1.48** |

In Table 5, the UGD correction uses the published R1 scores for the second setting (62.28% to 61.81%). The mean in Sec. 4.3 refers to the first setting.

In Sec. 4.1, the number of clothing items in [In-Shop](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/InShopRetrieval.html) should read **7,982** instead of 7,986.

</details>

**2. ResNet101-IBN on MSMT17.** We set the final-stage downsampling stride to 1, retrained ResNet101-IBN, and updated the ACD results below.

<details>
<summary>View updated ResNet101-IBN results on MSMT17</summary>

Values in parentheses show the gain over the corresponding baseline in percentage points.

| Method | mAP (%) | R1 (%) |
|:---|---:|---:|
| FitNet | 38.28 | 56.38 |
| FitNet + ACD | 40.63 (+2.35) | 59.20 (+2.82) |
| CC | 39.68 | 58.08 |
| CC + ACD | 40.63 (+0.95) | 59.20 (+1.12) |
| CSD | 39.31 | 57.39 |
| CSD + ACD | 40.72 (+1.41) | 58.98 (+1.59) |
| RAML | 39.76 | 58.29 |
| RAML + ACD | 41.20 (+1.44) | 59.77 (+1.48) |
| ROP | 37.25 | 56.81 |
| ROP + ACD | 39.10 (+1.85) | 58.26 (+1.45) |
| D3still | 40.90 | 60.17 |
| D3still + ACD | 42.43 (+1.53) | 61.85 (+1.68) |
| UGD | 41.98 | 61.22 |
| UGD + ACD | 41.99 (+0.01) | 61.63 (+0.41) |

</details>

## Introduction

We evaluate ACD with seven distillation methods on Caltech-UCSD Birds 200 (CUB-200-2011), In-Shop Clothes Retrieval (In-Shop), Stanford Online Products (SOP), MSMT17, and VeRi-776.

| Method | Venue | Year |
|:---|:---|---:|
| [FitNet](https://arxiv.org/abs/1412.6550) | ICLR | 2015 |
| [CC](https://openaccess.thecvf.com/content_ICCV_2019/html/Peng_Correlation_Congruence_for_Knowledge_Distillation_ICCV_2019_paper.html) | ICCV | 2019 |
| [CSD](https://openaccess.thecvf.com/content/CVPR2022/html/Wu_Contextual_Similarity_Distillation_for_Asymmetric_Image_Retrieval_CVPR_2022_paper.html) | CVPR | 2022 |
| [RAML](https://openaccess.thecvf.com/content/WACV2023/html/Suma_Large-to-Small_Image_Resolution_Asymmetry_in_Deep_Metric_Learning_WACV_2023_paper.html) | WACV | 2023 |
| [ROP](https://openreview.net/forum?id=dYHYXZ3uGdQ) | ICLR | 2023 |
| [D3still](https://openaccess.thecvf.com/content/CVPR2024/html/Xie_D3still_Decoupled_Differential_Distillation_for_Asymmetric_Image_Retrieval_CVPR_2024_paper.html) | CVPR | 2024 |
| [UGD](https://www.sciencedirect.com/science/article/pii/S0893608025001820) | Neural Networks | 2025 |

## Installation

### Environment

- Python 3.10
- PyTorch 2.4.1
- torchvision 0.19.1
- ptflops 0.7.4
- CUDA 11.8

From the repository root, install the dependencies in your Python environment.

```bash
python -m pip install -r requirements.txt
```

## Getting started

### 0. Download the datasets

Download the prepared datasets from [Baidu Netdisk](https://pan.baidu.com/s/1-Ig5F4fMeABCergfTittYA?pwd=3c4c) or [Google Drive](https://drive.google.com/drive/folders/1CMXqNT3C25_Zy2gyKbC2NJipn90yc2pB?usp=sharing). Extract the archives into your data directory. For example, to extract CUB-200-2011 into `/home/user/data`, run

```bash
unzip CUB_200_2011.zip -d /home/user/data
```

The resulting directory structure should look like this.

```text
/home/user/data/
├── CUB_200_2011/
├── InShop/
├── Stanford_Online_Products/
├── MSMT17/
└── VeRi776/
```

### 1. Download the teacher models

Download the teacher checkpoints from [Baidu Netdisk](https://pan.baidu.com/s/1-LrkEMfUR49iZ-KK-ojR2g?pwd=hmqn) or [Google Drive](https://drive.google.com/drive/folders/1ThCSwQEcGzON9Ju8GXifIZU2MAomcqBO?usp=sharing) and save them in `ACD/download_teacher_ckpts/`.

### 2. Download the student models

Download the student checkpoints from [Baidu Netdisk](https://pan.baidu.com/s/1RHlkgFOdBnthTNxVgeVGRQ?pwd=sn5v) or [Google Drive](https://drive.google.com/drive/folders/1kOx5OtUalIcs6JAiVG-jo8Jxns2MySPI?usp=sharing) and save them in `ACD/download_student_ckpts/`.

### 3. Configure paths

Replace `XXXXX/ACD` in the `sys.path.append` call in `ACD/tools/train.py`, `ACD/tools/test.py`, and `ACD/tools/test_ours.py` with the absolute path to your project. For example, if the path is `/home/user/ACD`, use

```python
import os
import sys

sys.path.append(os.path.abspath("/home/user/ACD"))
```

Set `DATASETS.ROOT_DIR` in the YAML configuration to the absolute path of your data directory. For SOP, the configuration would look like this.

```yaml
DATASETS:
  NAMES: "SOP"
  ROOT_DIR: "/home/user/data"
```

### 4. Training

This example trains D3still with ACD on SOP using ResNet-101 (256 × 256) as the gallery network and ResNet-18 (64 × 64) as the query network. Run the command from the repository root.

```bash
python ACD/tools/train.py --cfg Training_Configs/SOP/ResNet101_256x256_ResNet18_64x64/D3.yaml
```

By default, training downloads ImageNet-pretrained weights on the first run. To use a different checkpoint, set `STUDENT_PRETRAIN_PATH` in the YAML configuration.

### 5. Evaluation

To speed up ranking, you can build the C extension from the repository root.

```bash
(
  cd ACD/utils/rank_cylib || exit 1
  python3 setup.py build_ext --inplace
)
```

#### 5.1 Asymmetric image retrieval

Use the same configuration as in the training example.

```bash
python ACD/tools/test.py --cfg Training_Configs/SOP/ResNet101_256x256_ResNet18_64x64/D3.yaml
```

#### 5.2 Symmetric image retrieval

Set the distiller type to `"NONE"` in the YAML configuration.

```yaml
DISTILLER:
  TYPE: "NONE"
```

Then run the symmetric retrieval evaluation.

```bash
python ACD/tools/test_ours.py --cfg Training_Configs/SOP/ResNet101_256x256_ResNet18_64x64/D3.yaml
```

## Custom distillation method

1. Create a Python file in `ACD/distillers/` and define a subclass of `Distiller`. Use the following template.

   ```python
   from ._base import Distiller

   class MyDistiller(Distiller):
       def __init__(self, student, teacher, cfg):
           super().__init__(student, teacher)
           self.hyper1 = cfg.MyDistiller.hyper1

       def forward_train(
           self, image, kd_student_image, kd_teacher_image, target, kd_target, **kwargs
       ):
           # Implement the forward pass and return logits and a dictionary of losses.
           raise NotImplementedError
   ```

   If the method adds trainable modules, override `get_learnable_parameters`. To report the extra parameter count, override `get_extra_parameters`.

2. Register the distiller in `distiller_dict` in `ACD/distillers/__init__.py`.
3. Define the corresponding hyperparameters in `ACD/config/defaults.py`.
4. Create a YAML configuration and test the new method.

## Citation

If you use this repository in your research, please consider citing the relevant papers.

```bibtex
@InProceedings{ACD,
    author    = {Xie, Yi and Zhang, Huaidong and Luo, Xuandi and Zhou, Yan and He, Shengfeng},
    title     = {Asymmetric Collaborative Distillation for Asymmetric Image Retrieval},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
    month     = {June},
    year      = {2026},
    pages     = {6706-6716}
}
```

```bibtex
@InProceedings{Xie_2024_CVPR,
    author    = {Xie, Yi and Lin, Yihong and Cai, Wenjie and Xu, Xuemiao and Zhang, Huaidong and Du, Yong and He, Shengfeng},
    title     = {D3still: Decoupled Differential Distillation for Asymmetric Image Retrieval},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {17181-17190}
}
```

```bibtex
@article{zhang2025unambiguous,
    title     = {Unambiguous granularity distillation for asymmetric image retrieval},
    author    = {Zhang, Hongrui and Xie, Yi and Zhang, Haoquan and Xu, Cheng and Luo, Xuandi and Chen, Donglei and Xu, Xuemiao and Zhang, Huaidong and Heng, Pheng Ann and He, Shengfeng},
    journal   = {Neural Networks},
    volume    = {187},
    pages     = {107303},
    year      = {2025},
    publisher = {Elsevier}
}
```

## License

ACD is released under the [MIT License](LICENSE).

## Acknowledgments

We thank the authors of [AIR-Distiller](https://github.com/SCY-X/D3still) and [DKD](https://github.com/megvii-research/mdistiller) for sharing their code.
