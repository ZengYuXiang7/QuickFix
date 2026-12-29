# QuickFix: Online Sparse Network Monitoring via Predictive Error Compensation

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Published in [IEEE Transactions on Mobile Computing](https://doi.org/10.1109/TMC.2026.3752981), 2026.

## Abstract

Network monitoring provides critical visibility into resource availability, performance, and reliability. This visibility supports applications such as anomaly detection and data flow optimization. Conventional monitoring techniques, with a sparse sampling strategy to reduce sampling cost, require low-rank imputers to recover an intact view. While cost-effective, the imputers suffer from time-consuming iterative gradient updates, making them insufficient for online real-time inference. In this paper, we introduce QuickFix, a real-time network measurement data recovery framework designed to address these challenges. Our approach includes two key innovations: (1) Predictive error compensation, enabling efficient error correction without needing gradient descent; (2) An asynchronous update algorithm, which updates the model in the background. QuickFix utilizes base models with an extender that predicts future embeddings based on past data. The base model and extender are updated periodically. In contrast, the predictive model adapts in real-time using an efficient error memory that maps intermediate representations to predictive errors, enabling error corrections without gradient descent and ensuring fast and scalable learning during test time. We conduct extensive experiments to evaluate the proposed model, showing that QuickFix achieves comparable accuracy to offline methods while improving both efficiency and real-time performance, demonstrating its potential for efficient and effective network monitoring in dynamic environments.

## Project Structure

```
QuickFix/
├── datasets/           # Data loading and processing modules
├── modules/            # Model implementations
│   ├── offline/        # Offline baselines and components
│   └── online/         # Online models including QuickFix
│       ├── quickfix/   # QuickFix implementation
│       ├── stc/        # DSTC reproduction (Xie et al. 2018)
│       ├── stf/        # STF reproduction (Ahn et al. 2021)
│       └── nmmf_stream/ # NMMF-Stream online adaptation
├── utils/              # Utility functions (metrics, logging, dataloading)
├── scripts/            # Shell scripts for running experiments
├── extra/              # Supplementary experiments (noise robustness, async speed, perf)
├── run_ours_quickfix.py     # QuickFix main entry
├── run_offline_ntc.py          # Offline baselines entry (LTP/NTF/NTC/NTM/NCP/CoSTCo)
├── run_online_finetune.py     # Online baseline: Finetune
├── run_online_newonly.py      # Online baseline: NewOnly
├── run_online_lightnestle.py  # Online baseline: LightNestle
├── run_online_stc.py          # Online baseline: DSTC (Xie et al. 2018)
├── run_online_stf.py          # Online baseline: STF (Ahn et al. 2021)
├── run_online_nmmf_stream.py  # Online baseline: NMMF-Stream
├── requirements.txt    # Project dependencies
└── README.md           # This file
```


## Usage
### Prepare Data and Environment

#### 1) Download Datasets

Download all datasets from Google Drive: [Click here to download](https://drive.google.com/drive/folders/19f2uiAQlqsbqtlLgEcEMii2buSqFh93g?usp=drive_link)

After downloading, place the dataset files (e.g., `geant.npy`, `abilene.npy`) in the `datasets/` directory.

Expected structure:

```text
datasets/
├── geant.npy
├── abilene.npy
├── harvard226.npy
└── wsdream.npy
```

#### 2) Install Dependencies
Install all packages required.
```bash
pip install -r requirements.txt
```

#### Experiment Environment

| Component | Configuration |
|---|---|
| CPU | Intel Core i9-13900K |
| GPU | NVIDIA GeForce RTX 4090 (24 GB) |
| OS | Ubuntu 22.04 |
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| CUDA | 13.0 |
| NVIDIA Driver | 595.71.05 |

### Run QuickFix

To run the QuickFix model on the dataset (e.g., Abilene):

```bash
uv run python run_ours_quickfix.py --dataset abilene --device cuda --model QuickFix-t
```
More arguments could be found in `run_ours_quickfix.py`.

### Run Offline Baselines

We provide several offline baselines including LTP, NTF, NTC, NTM, NCP, and CoSTCo. You can run them using `run_offline_ntc.py`.

Example:
```bash
uv run python run_offline_ntc.py --dataset abilene --model LTP --density 0.10
```

Available models: `LTP`, `NTF`, `NTC`, `NTM`, `NCP`, `CoSTCo`.

#### Gradient-free baselines

`scripts/run_gradient_free.sh` runs the interpolation, kNN, latent-kNN, and
residual-kNN experiments.

### Run Online Baselines

We also provide online baselines for comparison.

#### LightNestle
To run the LightNestle model:
```bash
uv run python run_online_lightnestle.py --dataset abilene --model LightNestle --density 0.10
```

#### NewOnly & Finetune
To run NewOnly (training a new model from scratch at each stage) or Finetune (continuously finetuning the model):

**NewOnly:**
```bash
uv run python run_online_newonly.py --dataset abilene --model NewOnly --density 0.10
```

**Finetune:**
```bash
uv run python run_online_finetune.py --dataset abilene --model Finetune --density 0.10
```

#### Reproduced Online Baselines

Three online baselines from prior work are additionally reproduced as independent
implementations (no third-party source is vendored):

- **DSTC** (Xie et al., TON 2018): `uv run python run_online_stc.py --dataset geant --variant dstc`
- **STF** (Ahn et al., 2021): `uv run python run_online_stf.py --dataset geant`
- **NMMF-Stream**: `uv run python run_online_nmmf_stream.py --dataset geant`

STF's original code ships without a license file, so we re-implemented it rather than
vendoring the author's source. NMMF-Stream's third-party `author_source/` reference
files are intentionally excluded from this repository.

#### Speed experiments

```bash
bash scripts/run_cuda_inference_speed.sh
bash scripts/run_async_speed.sh
```

### Common Arguments
- `--dataset`: The dataset to use.
- `--density`: Sampling density.
- `--device`: Device to run on.
- `--rounds`: Number of experimental rounds for repeating.
- `--topk`: Top-k error compensation.

## Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@article{Li_2026,
  title={QuickFix: Online Sparse Network Monitoring via Predictive Error Compensation},
  author={Li, Yuhui and Zeng, Yuxiang and Liang, Wei and Liang, Cangming and Diao, Zulong and Xie, Kun and Li, Kenli},
  journal={IEEE Transactions on Mobile Computing},
  publisher={Institute of Electrical and Electronics Engineers (IEEE)},
  year={2026},
  pages={1--16},
  doi={10.1109/TMC.2026.3752981}
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
