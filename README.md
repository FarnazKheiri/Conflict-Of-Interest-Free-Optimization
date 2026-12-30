# Conflict-of-Interest-Free Optimization for Reducing Data Center Bias
 
Code for the paper "Mitigating data center bias in cancer classification: Transfer bias unlearning and feature size reduction via conflict-of-interest free multi-objective optimization" (*Artificial Intelligence in Medicine*, 2026). [Read the paper](https://doi.org/10.1016/j.artmed.2026.103351)
 
> **Status:** these scripts were exported from research notebooks and are being cleaned up. Some variable names and paths need adjusting before they run, and the pretrained model's weights file is not included yet.
 
## Overview
 
Cancer classifiers trained on images from several hospitals can learn to recognize the hospital instead of the disease. They then perform worse on images from hospitals they have never seen.
 
This project reduces that bias by learning a small new layer on top of a pretrained model's features. The NSGA-II algorithm searches for layer weights that meet two goals:
 
1. **Lower** the ability to predict which data center an image came from
2. **Raise** the ability to predict the cancer type
 
The new layer also reduces the features to 8 dimensions.
 
**What "conflict-of-interest free" means:** when a sample is classified with k-nearest neighbors (KNN), training samples from the same data center are left out. A sample therefore cannot be classified correctly just because it matches others from its own hospital.
 
## Repository structure
 
| File | Purpose |
|---|---|
| `data_loading.py` | Loads and splits the images, then extracts features with the pretrained model |
| `Multi_objective_Conflict_Of_Interest_Free_Optimization.py` | Proposed method: unlearning with NSGA-II |
| `adversarial_learning.py` | Comparison method: adversarial learning |
| `multi_task_learning.py` | Comparison method: multi-task learning |
| `pretrained_model/` | Pretrained TensorFlow model used for feature extraction |
 
## Requirements
 
- Python 3.10
- TensorFlow 2.10
- pymoo, scikit-learn and NumPy
 
```bash
pip install "tensorflow==2.10.*" "numpy<2" scikit-learn pymoo
```
 
## Dataset
 
The experiments use a balanced subset of The Cancer Genome Atlas (TCGA): [download from Google Drive](https://drive.google.com/drive/folders/1FU40tvcKCHGqQnmzPha2dtCAWNZpViR-?usp=sharing).
 
Place the files in a folder named `data/`, and create an empty folder named `output/` for the extracted features.
 
## Usage
 
Run the scripts from the main folder in this order:
 
```bash
# 1. Extract features
python data_loading.py
 
# 2. Run the proposed method
python Multi_objective_Conflict_Of_Interest_Free_Optimization.py
 
# 3. Run the comparison methods (optional)
python adversarial_learning.py
python multi_task_learning.py
```
 
## Main components
 
**`KNN_class(finetuned_training_features, finetuned_validation_features)`**
Predicts cancer labels for the validation samples with KNN (`n_neighbors=3`), leaving out training samples from the same data center.
 
**`WeightOptimizationProblem`**
Defines the optimization problem in pymoo.
 
| Setting | Value |
|---|---|
| Variables | Weights of the new layer, each from -1 to 1 |
| Objective 1 | Minimize the weighted F1 score for data center prediction |
| Objective 2 | Maximize the weighted F1 score for cancer prediction |
| Algorithm | NSGA-II, population 200, 100 generations |
 
## Citation
 
If you use this code, please cite our paper:
 
> Kheiri, F., Rahnamayan, S., & Makrehchi, M. (2026). Mitigating data center bias in cancer classification: Transfer bias unlearning and feature size reduction via conflict-of-interest free multi-objective optimization. *Artificial Intelligence in Medicine*, 174, 103351. https://doi.org/10.1016/j.artmed.2026.103351
 
```bibtex
@article{kheiri2026mitigating,
  title   = {Mitigating data center bias in cancer classification: Transfer bias unlearning and feature size reduction via conflict-of-interest free multi-objective optimization},
  author  = {Kheiri, Farnaz and Rahnamayan, Shahryar and Makrehchi, Masoud},
  journal = {Artificial Intelligence in Medicine},
  volume  = {174},
  pages   = {103351},
  year    = {2026},
  doi     = {10.1016/j.artmed.2026.103351}
}
```
 
## Contact
 
Farnaz Kheiri · [LinkedIn](https://linkedin.com/in/farnaz-kheiri) · [Google Scholar](https://scholar.google.ca/citations?user=FOqUAdEAAAAJ)
 
