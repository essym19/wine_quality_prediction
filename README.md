# Wine Quality Prediction

A machine learning project that predicts the quality of red wine based on its physicochemical properties using classification algorithms in Python.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Workflow](#workflow)
  - [1. Data Loading](#1-data-loading)
  - [2. Data Quality Checks](#2-data-quality-checks)
  - [3. Exploratory Data Analysis](#3-exploratory-data-analysis)
  - [4. Feature and Target Separation](#4-feature-and-target-separation)
  - [5. Train/Test Split](#5-traintest-split)
  - [6. Model Training — Logistic Regression](#6-model-training--logistic-regression)
  - [7. Model Evaluation](#7-model-evaluation)
- [Results](#results)
- [Key Findings and Observations](#key-findings-and-observations)
- [Conclusion](#conclusion)
- [Future Improvements](#future-improvements)

---

## Project Overview

Wine quality assessment is traditionally done by human experts through sensory evaluation — a process that is both time-consuming and subjective. This project explores whether we can automate wine quality prediction using measurable physicochemical properties (such as acidity, sugar content, alcohol level, etc.) and machine learning.

The task is framed as a **multi-class classification problem**, where the goal is to predict a wine's quality score on a scale from 3 to 8, based on 11 chemical input features.

---

## Dataset

**File:** `wine-quality.csv`

| Property | Value |
|---|---|
| Total Samples | 1,143 |
| Total Columns | 13 (11 features + 1 target + 1 ID) |
| Missing Values | None |
| Duplicate Rows | None |
| Target Variable | `quality` (integer score from 3 to 8) |

### Features

| Feature | Description |
|---|---|
| `fixed acidity` | Non-volatile acids that do not evaporate easily (tartaric acid, g/dm³) |
| `volatile acidity` | Amount of acetic acid — high levels lead to an unpleasant vinegar taste |
| `citric acid` | Found in small quantities; adds freshness and flavor |
| `residual sugar` | Amount of sugar remaining after fermentation stops (g/dm³) |
| `chlorides` | Amount of salt in the wine |
| `free sulfur dioxide` | Free form of SO₂ that prevents microbial growth and oxidation |
| `total sulfur dioxide` | Total amount of free + bound SO₂ |
| `density` | Density of the wine (g/cm³) — related to alcohol and sugar content |
| `pH` | Acidity/basicity scale (most wines fall between 3–4) |
| `sulphates` | Wine additive that contributes to SO₂ levels, acts as antimicrobial |
| `alcohol` | Percentage of alcohol content by volume |

### Target Variable — Quality Distribution

| Quality Score | Number of Samples |
|---|---|
| 3 | 6 |
| 4 | 33 |
| 5 | 483 |
| 6 | 462 |
| 7 | 143 |
| 8 | 16 |

> **Note:** The dataset is heavily skewed toward quality scores of 5 and 6, which represent ~82% of all samples. Quality scores of 3, 4, and 8 are very underrepresented (minority classes).

---


## Results

### Overall Accuracy

| Metric | Value |
|---|---|
| **Accuracy** | **53.7%** |

### Classification Report

| Quality Score | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| 4 | 0.00 | 0.00 | 0.00 | 6 |
| 5 | 0.63 | 0.46 | 0.53 | 96 |
| 6 | 0.50 | 0.80 | 0.61 | 99 |
| 7 | 0.00 | 0.00 | 0.00 | 26 |
| 8 | 0.00 | 0.00 | 0.00 | 2 |
| **Accuracy** | | | **0.54** | **229** |
| Macro avg | 0.23 | 0.25 | 0.23 | 229 |
| Weighted avg | 0.48 | 0.54 | 0.49 | 229 |

### Interpretation

- The model **correctly predicted** quality scores of 5 and 6, which are the dominant classes in the dataset.
- The model **completely failed** to predict quality scores of 4, 7, and 8 (precision and recall of 0.00 for all three). This is a direct consequence of **class imbalance** — with very few examples of minority classes, the model has insufficient data to learn their patterns and instead defaults to predicting the majority classes.
- The macro-average F1-score of 0.23 reflects this imbalance — it treats all classes equally and exposes how poorly the model handles rare quality scores.

---

## Key Findings and Observations

1. **Class Imbalance is the Primary Challenge:** Over 82% of wines are rated 5 or 6. The model learns to predict these classes well but ignores minority classes (3, 4, 7, 8). Any model trained on this data without addressing imbalance will show this same bias.

2. **Logistic Regression Did Not Converge:** The convergence warning indicates the model's weights have not been optimally estimated. The unscaled features (which vary widely in range — e.g., `free sulfur dioxide` ranges from 1 to 68, while `density` is between 0.99 and 1.004) likely caused this. Feature scaling using `StandardScaler` or `MinMaxScaler` would help.

3. **Alcohol and Volatile Acidity Are the Most Important Signals:** From the correlation analysis, these two features carry the most information about wine quality and should be central to any modeling approach.

4. **Accuracy Alone Is Misleading:** A 53.7% accuracy may sound poor, but considering the model is completely blind to 3 out of 5 quality classes, even this figure is inflated by the model's success on the majority classes. Macro F1-score (0.23) is a much more honest metric here.

---

## Conclusion

This project successfully demonstrates a complete end-to-end machine learning workflow for wine quality prediction: from loading and cleaning the data, through exploratory analysis and correlation study, to training and evaluating a classification model.

The Logistic Regression baseline achieved **53.7% accuracy**, but the results clearly reveal the two core limitations of this approach:

**First**, the dataset suffers from significant **class imbalance**. With nearly all samples concentrated in quality scores 5 and 6, any model trained without explicitly handling this imbalance will ignore minority classes entirely. Techniques such as SMOTE (Synthetic Minority Oversampling Technique), class weighting (`class_weight='balanced'`), or resampling strategies are necessary to build a model that generalizes across all quality levels.

**Second**, Logistic Regression is an inherently **linear model**. Wine quality is unlikely to be a simple linear combination of its chemical properties — the relationships between features and quality scores are complex and non-linear. More powerful models such as **Random Forest**, **Gradient Boosting (XGBoost/LightGBM)**, or **Support Vector Machines** are better suited to capture these patterns and would be expected to significantly outperform the current baseline.

Beyond the modeling choices, the exploratory analysis yielded a chemically meaningful insight: **alcohol content** is the single strongest predictor of perceived quality, while **volatile acidity** (the vinegary component) is the strongest negative signal. These findings align with wine science literature, suggesting the dataset is high quality and the features are genuinely informative.

The path forward is clear: address class imbalance, scale the features, and experiment with ensemble tree-based models. With those improvements, this project has strong potential to achieve meaningfully higher predictive accuracy and serve as a reliable tool for automated wine quality assessment.

---

## Future Improvements

- **Feature Scaling:** Apply `StandardScaler` or `MinMaxScaler` before training to fix convergence issues and improve model performance.
- **Handle Class Imbalance:** Use SMOTE oversampling or `class_weight='balanced'` to give the model exposure to minority classes.
- **Try Stronger Models:** Evaluate Random Forest, XGBoost, or LightGBM — ensemble methods that handle non-linearity and class imbalance much better.
- **Hyperparameter Tuning:** Use `GridSearchCV` or `RandomizedSearchCV` to find optimal model parameters.
- **Binary Classification Simplification:** Reframe the problem as "good" (quality >= 7) vs "average/poor" (quality < 7) to reduce class imbalance and improve practical usefulness.
- **Feature Engineering:** Create interaction terms or drop low-correlation features (e.g., `residual sugar`, `Id`) to reduce noise.
- **Visualization:** Add confusion matrix heatmaps, feature importance plots, and distribution charts for deeper EDA insights.
