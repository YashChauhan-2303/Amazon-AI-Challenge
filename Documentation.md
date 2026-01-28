# ML Challenge 2025: Smart Product Pricing Solution

**Team Name:** Team Avenger  
**Team Members:** Yash Chauhan, Siddhant, Mehul, Abhishek   

---

## 1. Executive Summary
We developed a text-based machine learning model to predict optimal product prices using catalog information.  
The solution uses TF-IDF text vectorization combined with numeric feature engineering and a LightGBM regression model trained with 5-fold cross-validation.  
Our model achieved a best SMAPE score of **48%**, demonstrating strong predictive performance on the test set.

---

## 2. Methodology Overview

### 2.1 Problem Analysis
The goal was to learn a relationship between product attributes (mainly text descriptions and quantities) and their prices.  
During exploratory data analysis (EDA), we observed:
- Wide variation in prices across different product types.
- Presence of numeric and unit patterns (e.g., “500g”, “pack of 6”) that correlate with price.
- Textual details like brand names and quantities significantly affect pricing.
- Missing or non-downloadable images, hence initial focus on textual signals.

**Key Observations:**
- Price distributions are highly skewed (many low-priced items, few high-priced).
- Log transformation of price stabilizes variance.
- Simple lexical and numeric cues can provide strong predictive power.

### 2.2 Solution Strategy
**Approach Type:** Single Model (Text-based Regression)  
**Core Innovation:** Combination of textual TF-IDF features with custom engineered numeric features (IPQ, unit quantity, and text stats) for interpretable price prediction.

---

## 3. Model Architecture

### 3.1 Architecture Overview
```
catalog_content  →  TF-IDF Vectorizer (10k features)
                          ↓
         +----------------------------------+
         |   Numeric Features (IPQ, units,  |
         |   text length, word count, etc.) |
         +----------------------------------+
                          ↓
                 LightGBM Regressor
                          ↓
                 log(price) prediction
```

### 3.2 Model Components

**Text Processing Pipeline:**
- Preprocessing steps: lowercasing, TF-IDF vectorization, stopword removal, unigram + bigram extraction.  
- Model type: `TfidfVectorizer` (max_features=10,000, ngram_range=(1,2))  
- Key parameters: English stopwords, bi-grams enabled, capped feature size.

**Numeric Feature Pipeline:**
- Extracted features:  
  - `text_len`, `word_count`, `digit_count`  
  - `ipq` (Item Pack Quantity) from regex like “pack of 6”, “6 pcs”  
  - `unit_qty` (normalized quantity in kg/L)  
  - `has_image`, `has_currency` binary flags  

**Model:**
- Type: LightGBM Gradient Boosting Regressor  
- Parameters: learning_rate=0.05, num_leaves=127, feature_fraction=0.8, bagging_fraction=0.8  
- Training: 5-fold cross-validation on log-transformed prices (`log1p(price)`)

---

## 4. Model Performance

### 4.1 Validation Results
- **Best SMAPE Score:** 48%  
- **Cross-Validation SMAPE:** Averaged across 5 folds for robust validation  
- **Competition Rank:** Best rank 318, Final rank under 500 / 10,000+ teams

The SMAPE was computed as the average across 5 folds, ensuring robust validation instead of a single train-test split.

---

## 5. Conclusion
This model demonstrates that textual and quantitative patterns in product descriptions can effectively predict prices even without image data.  
The LightGBM-based regression pipeline achieves **48% SMAPE** on the test set, securing a top 500 finish among 10,000+ participating teams.  
The model provides a strong foundation for future improvements including multimodal features (text + images), advanced NLP embeddings, and ensemble methods.

---

## Appendix

### A. Code Artefacts
Complete code directory (train_baseline.ipynb and helper files):  
[Upload your notebook/code ZIP to Google Drive and paste link here]

### B. Additional Results
- Validation across 5 folds showed consistent convergence between 350–400 boosting rounds
- Early stopping improved training efficiency by approximately 30%
- Model demonstrates robust performance across different product categories
