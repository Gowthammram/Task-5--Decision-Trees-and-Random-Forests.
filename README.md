# Task 5: Decision Trees and Random Forests — Heart Disease Classification

**Elevate Labs AI & ML Internship**  
A beginner-friendly, end-to-end machine learning project comparing single **Decision Trees** (unconstrained vs. depth-pruned) and **Random Forests** on the **UCI Cleveland Heart Disease** dataset.

> **Educational Disclaimer:** This project is strictly for learning machine learning concepts. Feature importances and model predictions reflect statistical associations in historical data and **do not prove medical causation** or provide clinical diagnosis.

---

## Project Structure

```text
Task-5-Decision-Trees/
├── .venv/                              # Isolated Python 3.11.7 virtual environment (ignored in git)
├── .gitignore
├── data/
│   ├── processed.cleveland.data        # UCI Cleveland Heart Disease raw dataset (303 samples x 14 cols)
│   └── heart-disease.names             # Official UCI attribute & target documentation
├── plots/
│   ├── phase2_class_distribution.png   # Raw (0-4) and binary (0/1) target distributions
│   ├── phase4_decision_tree.png        # Visualized Decision Tree (max_depth=3)
│   ├── phase5_overfitting_analysis.png # Train vs. 5-fold CV vs. Test accuracy across max_depth
│   ├── phase6_model_comparison.png     # Accuracy comparison & confusion matrices
│   ├── phase7_feature_importance.png   # Top 10 feature importances (RF vs. Tuned DT)
│   └── phase8_cross_validation.png     # 5-fold StratifiedKFold accuracy & variation
├── decision_trees_random_forest.ipynb  # Complete, reproducible Jupyter Notebook
├── requirements.txt                    # Exact Python dependencies
└── README.md                           # Project documentation & interview Q&A
```

---

## Dataset Summary
- **Source:** [UCI Machine Learning Repository — Heart Disease (Cleveland)](https://archive.ics.uci.edu/ml/datasets/heart+disease) (`processed.cleveland.data`, Robert Detrano, M.D., Ph.D.)
- **Samples & Features:** `303` patients, `13` input features (`6` numerical, `7` categorical), `0` duplicate rows
- **Missing Values:** `6` total missing cells (`ca`: 4, `thal`: 2), encoded as `?` in the raw file
- **Target Variable (`target`):** Derived from `num` (`0` = No Heart Disease: **164 samples / 54.13%**; `1` = Heart Disease Present for `num > 0`: **139 samples / 45.87%**)

---

## How to Run in VS Code
1. Open the `Task-5-Decision-Trees` folder in VS Code.
2. Activate the Python 3.11 virtual environment in PowerShell:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\.venv\Scripts\Activate.ps1
   ```
   *(Or recreate it fresh with `py -3.11 -m venv .venv` and `pip install -r requirements.txt`.)*
3. Open `decision_trees_random_forest.ipynb`, select the **`.venv` Python 3.11.7** kernel, and click **Run All**.

---

## Key Results Summary (`random_state=42`)

### 1. Single 80/20 Stratified Split (242 Train / 61 Test)
| Model | Train Accuracy | Test Accuracy | Notes |
| --- | :---: | :---: | --- |
| Baseline Decision Tree (unconstrained, depth=11, 48 leaves) | **100.00%** | **78.69%** | Clear overfitting (+21.31% gap) |
| Tuned Decision Tree (`max_depth=3`, selected via train CV) | **84.30%** | **86.89%** | Pruning fixed overfitting (+8.20% test gain) |
| Random Forest (`n_estimators=200`) | **100.00%** | **86.89%** | Strong test recall (0.93 for Disease class) |

### 2. 5-Fold Stratified Cross-Validation (Full 303 Samples)
| Model | Mean CV Accuracy | Std Dev | Fold Range |
| --- | :---: | :---: | :---: |
| Baseline Decision Tree (unconstrained) | **77.19%** | `0.0610` | `0.6667 – 0.8525` |
| Tuned Decision Tree (`max_depth=3`) | **79.19%** | `0.0486` | `0.7000 – 0.8361` |
| **Random Forest (200 trees)** | **82.51%** | **`0.0218`** | **`0.7869 – 0.8525`** |

**Takeaway:** While a single 61-patient test split made Tuned DT and Random Forest tie at `86.89%`, 5-fold cross-validation reveals that **Random Forest achieves both the highest average accuracy (82.51%) and less than half the score variation (`±0.0218`)** compared to a single Decision Tree.

---

## Answers to the 8 Interview Questions (Decision Trees & Random Forests)

1. **How does a Decision Tree decide where to split the data?**  
   At each node, the tree searches across features and thresholds to pick the split that makes the resulting child groups as "pure" as possible (mostly one class). By default, Scikit-learn minimizes **Gini impurity** (or **Entropy / Information Gain**), which measures how mixed the classes are in a node (`0.0` = completely pure).

2. **What causes overfitting in a Decision Tree, and how do you control it?**  
   If left unconstrained (`max_depth=None`), a tree keeps splitting until every leaf is pure (our baseline tree grew to depth `11` with `48` leaves and hit `100%` training accuracy, memorizing noise, while dropping to `78.69%` on the test set). You control overfitting via **pre-pruning** (`max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`) or **post-pruning** (`ccp_alpha`), chosen using cross-validation rather than the test set.

3. **What is the difference between Gini Impurity and Entropy?**  
   Both measure node impurity (`0` when pure, max when classes are 50/50):  
   - **Gini Impurity:** $1 - \sum p_i^2$ (faster to compute because it avoids logarithms; default in Scikit-learn).  
   - **Entropy:** $-\sum p_i \log_2(p_i)$ (comes from information theory). In practice, both usually produce very similar trees.

4. **What is Bagging (Bootstrap Aggregating)?**  
   Bagging trains multiple copies of a high-variance model (like a Decision Tree) on different **bootstrap samples**—random subsets drawn *with replacement* from the training data—and combines their outputs by majority vote (classification) or averaging (regression) to reduce variance.

5. **How does a Random Forest improve upon Bagging and a single Decision Tree?**  
   A Random Forest adds a second layer of randomness on top of bagging: at every split inside each tree, it only considers a **random subset of features** (`max_features='sqrt'`). This prevents all trees from making the exact same strong root split, **decorrelating the trees** so their ensemble vote is much more accurate and stable (`82.51% ± 2.18%` CV vs. `77.19% ± 6.10%` for an unconstrained tree).

6. **Do Decision Trees and Random Forests require feature scaling (`StandardScaler` / normalization)?**  
   **No.** Tree models only check threshold inequalities (`feature <= threshold`), which are invariant to monotonic transformations like scaling or shifting. However, nominal categorical features (such as `cp` or `thal`) still benefit from `OneHotEncoder` so arbitrary category codes are not treated as ordered numbers.

7. **How is feature importance computed in Random Forests, and what are its limitations?**  
   Scikit-learn's `feature_importances_` uses **Mean Decrease in Impurity (MDI)**—how much each feature reduces Gini impurity across all splits, averaged over all trees. **Limitations:** (a) MDI can favor continuous/high-cardinality features, (b) correlated features split importance credit between each other, and (c) **high feature importance only reflects predictive association, never medical or real-world causation.**

8. **Why do we evaluate models with `StratifiedKFold` cross-validation instead of relying only on a single train/test split?**  
   On smaller datasets (303 samples -> 61 test samples), a single split can look unusually lucky or unlucky depending on which samples land in the test set. `StratifiedKFold` splits the data into $K$ equal folds while preserving the class ratio (`~54% / ~46%`) in every fold, giving us both the **mean** performance and **standard deviation** across all samples.
