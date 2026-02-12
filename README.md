# QuickFix: : Online Sparse Network Monitoring via Predictive Error Compensation

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

> ⚠️ **Warning**: This paper is currently under review. The code provided here may not be the finalized version.

## Abstract

Network monitoring provides critical visibility into resource availability, performance, and reliability. This visibility supports applications such as anomaly detection and data flow optimization. Conventional monitoring techniques, with a sparse sampling strategy to reduce sampling cost, require low-rank imputers to recover an intact view. While cost-effective, the imputers suffer from time-consuming iterative gradient updates, making them insufficient for online real-time inference. In this paper, we introduce QuickFix, a real-time network measurement data recovery framework designed to address these challenges. Our approach includes two key innovations: (1) Predictive error compensation, enabling efficient error correction without needing gradient descent; (2) An asynchronous update algorithm, which updates the model in the background. QuickFix utilizes base models with an extender that predicts future embeddings based on past data. The base model and extender are updated periodically. In contrast, the predictive model adapts in real-time using an efficient error memory that maps intermediate representations to predictive errors, enabling error corrections without gradient descent and ensuring fast and scalable learning during test time. We conduct extensive experiments to evaluate the proposed model, showing that QuickFix achieves comparable accuracy to offline methods while improving both efficiency and real-time performance, demonstrating its potential for efficient and effective network monitoring in dynamic environments.

## Project Structure

```
QuickFix/
├── datasets/           # Data loading and processing modules
├── modules/            # Model implementations
│   ├── offline/        # Offline baselines and components
│   └── online/         # Online models including QuickFix
│       └── quickfix/   # QuickFix implementation
├── utils/              # Utility functions (metrics, logging, dataloading)
├── scripts/            # Shell scripts for running experiments
├── run_quickfix.py     # Main entry point for QuickFix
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
├── harvard.npy
└── wsdream.npy
```

#### 2) Install Dependencies
Install all packages required.
```bash
pip install -r requirements.txt
```

### Run QuickFix

To run the QuickFix model on the dataset (e.g., Abilene):

```bash
python run_quickfix.py --dataset abilene --device cuda --model QuickFix-t
```
More arguments could be found in `run_quickfix.py`.

### Run Offline Baselines

We provide several offline baselines including LTP, NTF, NTC, NTM, NCP, and CoSTCo. You can run them using `run_ntc.py`.

Example:
```bash
python run_ntc.py --dataset abilene --model LTP --density 0.10
```

Available models: `LTP`, `NTF`, `NTC`, `NTM`, `NCP`, `CoSTCo`.

### Run Online Baselines

We also provide online baselines for comparison.

#### LightNestle
To run the LightNestle model:
```bash
python run_lightnestle.py --dataset abilene --model LightNestle --density 0.10
```

#### NewOnly & Finetune
To run NewOnly (training a new model from scratch at each stage) or Finetune (continuously finetuning the model):

**NewOnly:**
```bash
python run_newonly.py --dataset abilene --model NewOnly --density 0.10
```

**Finetune:**
```bash
python run_finetune.py --dataset abilene --model Finetune --density 0.10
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
@article{quickfix2024,
  title={QuickFix: Online Sparse Network Monitoring via
Predictive Error Compensation},
  author={Yuhui Li, Yuxiang Zeng, Wei Liang, Cangming Liang, Zulong Diao, Kun Xie, Kenli Li},
  journal={Under Review},
  year={2026}
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
