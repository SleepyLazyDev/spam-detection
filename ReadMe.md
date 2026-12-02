
# SMS Spam Detection System

An end-to-end machine learning project that classifies SMS messages as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP) and supervised machine learning.

The project implements two classification algorithms:

- Logistic Regression
- XGBoost

Text preprocessing and TF-IDF feature extraction are used to transform raw SMS messages into numerical representations suitable for machine learning.

The trained models are integrated into a modular Python application that supports model training, evaluation, and real-time message classification through a command-line interface.



## Features

- **Text Preprocessing:** Cleans and normalizes raw SMS messages.
- **Feature Extraction:** Uses TF-IDF with unigram and bigram features.
- **Model Training:** Implements Logistic Regression and XGBoost classifiers.
- **Hyperparameter Optimization:** Uses GridSearchCV with stratified 5-fold cross-validation.
- **Model Evaluation:** Evaluates classifiers using accuracy, precision, recall, F1-score, and PR-AUC.
- **Model Persistence:** Saves trained pipelines using Joblib.
- **Message Classification:** Supports predictions through a command-line interface.
- **Modular Architecture:** Separates preprocessing, training, evaluation, model definitions, and inference.



## Dataset

The project uses the SMS Spam Collection dataset, containing SMS messages labelled as either spam or ham.

Each record consists of:
- `label`: Message category (`ham` or `spam`).
- `message`: Raw SMS text.


### Dataset Attribution

This project uses the [SMS Spam Collection Dataset](https://www.dt.fee.unicamp.br/~tiago/smsspamcollection/).

The dataset was collected and made available by Tiago A. Almeida and José María Gómez Hidalgo.

If you use this dataset in your research or projects, please acknowledge the original authors and refer to their associated publication:

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. Proceedings of the 2011 ACM Symposium on Document Engineering.

Original dataset: https://www.dt.fee.unicamp.br/~tiago/smsspamcollection/


### Dataset Statistics

| Description | Count |
|---|---:|
| Original messages | 5,572 |
| Duplicate records removed | 403 |
| Final messages | 5,169 |
| Ham messages | 4,516 |
| Spam messages | 653 |

The dataset contains approximately 86.6% ham messages and 13.4% spam messages, indicating a moderate class imbalance.

### Data Cleaning

The following steps were performed:
1. Removed duplicate records.
2. Removed missing values.
3. Converted categorical labels into numerical values:
   - Ham -> 0
   - Spam -> 1



## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset distribution and identify patterns in SMS messages.

Key observations:

- The dataset is imbalanced, with ham messages forming approximately 86.6% of the samples.
- Spam messages tend to be longer than ham messages.
- The average message length was approximately 71.6 characters for ham and 139.1 characters for spam.
- Duplicate records were identified and removed before model training.
- No conflicting labels were found among duplicate messages.

These observations helped guide preprocessing, feature extraction, and model evaluation.



## Text Preprocessing

Raw SMS messages contain noise and inconsistencies that can affect model performance. A preprocessing pipeline was implemented to normalize the text before feature extraction.

The following operations are performed:

1. **Lowercasing:** Converts all text to lowercase to maintain consistency.
2. **URL Removal:** Removes URLs and web links using regular expressions.
3. **Special Character Removal:** Removes punctuation and non-alphanumeric characters.
4. **Whitespace Normalization:** Removes unnecessary spaces and normalizes whitespace.


Preprocessing is implemented as a reusable function and integrated directly into the machine learning pipeline.



## Feature Extraction

Machine learning classifiers cannot directly process raw text. Therefore, TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert SMS messages into numerical feature vectors.

TF-IDF assigns importance to words based on:
- **Term Frequency (TF):** How frequently a term appears in a message.
- **Inverse Document Frequency (IDF):** How informative a term is across the entire dataset.

The implementation uses `TfidfVectorizer` with the following configuration:

| Parameter | Value | Purpose |
|---|---|---|
| `ngram_range` | (1, 2) | Captures individual words and consecutive word pairs |
| `min_df` | 3 | Ignores terms appearing in fewer than 3 documents |
| `max_df` | 0.95 | Ignores terms appearing in more than 95% of documents |
| `sublinear_tf` | True | Applies logarithmic term-frequency scaling |

### Why Unigrams and Bigrams?

Unigrams capture individual terms, while bigrams capture pairs of consecutive terms.

For example:
- Unigrams: `free`, `prize`, `claim`
- Bigrams: `free prize`, `claim now`

Bigrams help preserve useful contextual patterns that individual words may not capture.



### Machine Learning Pipeline

The preprocessing, feature extraction, and classification stages are combined using Scikit-learn's `Pipeline`.

The complete workflow is:

Raw SMS Message
       ↓
Text Preprocessing
       ↓
TF-IDF Vectorization
       ↓
Feature Vectors
       ↓
Classification Model
       ↓
Ham / Spam Prediction

Integrating these stages into a single pipeline ensures that the same transformations are consistently applied during both training and inference.



## Model Development

Two supervised machine learning classifiers were implemented and compared.

### 1. Logistic Regression

A linear classification algorithm used as the primary model. It works effectively with high-dimensional, sparse TF-IDF features and provides a strong baseline for text classification.

The model uses balanced class weights to account for the imbalance between ham and spam messages.

### 2. XGBoost

An ensemble learning algorithm based on gradient-boosted decision trees. It was implemented to explore whether a nonlinear tree-based approach could improve classification performance over Logistic Regression.

Both classifiers were integrated into Scikit-learn pipelines containing text preprocessing and TF-IDF feature extraction.

## Hyperparameter Optimization

GridSearchCV was used to optimize both classifiers through stratified 5-fold cross-validation.

This involved evaluating multiple hyperparameter combinations across five folds and selecting the configuration with the best mean F1-score.

### Logistic Regression Search

Parameters explored:
- `C`: [0.01, 0.1, 1, 10]
- `class_weight`: [None, balanced]
- `ngram_range`: [(1,1), (1,2), (1,3)]
- `min_df`: [1, 2, 3]

Total configurations: 72  
Total cross-validation fits: 360

### XGBoost Search

Parameters explored:
- `n_estimators`: [100, 200, 300]
- `max_depth`: [3, 4, 5]
- `learning_rate`: [0.05, 0.1, 0.2]
- `subsample`: [0.8, 1.0]
- `colsample_bytree`: [0.8, 1.0]

Total configurations: 108  
Total cross-validation fits: 540

### Best Hyperparameters

**Logistic Regression**
- `C`: 10
- `class_weight`: balanced
- `min_df`: 3
- `ngram_range`: (1, 2)

**XGBoost**
- `n_estimators`: 300
- `max_depth`: 5
- `learning_rate`: 0.1
- `subsample`: 1.0
- `colsample_bytree`: 0.8



## Model Evaluation

Both models were evaluated using a stratified 80:20 train-test split with a fixed random state.

The following metrics were used:

- **Accuracy:** Overall proportion of correctly classified messages.
- **Precision:** Proportion of messages predicted as spam that were actually spam.
- **Recall:** Proportion of actual spam messages correctly detected.
- **F1-score:** Harmonic mean of precision and recall.
- **PR-AUC:** Measures the model's ability to distinguish spam from ham across different classification thresholds.

### Test Set Results

| Metric | Logistic Regression | XGBoost |
|---|---:|---:|
| Accuracy | **97.97%** | 97.87% |
| Precision | 92.31% | **98.23%** |
| Recall | **91.60%** | 84.73% |
| F1-score | **91.95%** | 90.98% |
| PR-AUC | **0.9669** | 0.9399 |

### Results and Model Selection

Logistic Regression achieved the best overall performance, with a higher F1-score, recall, and PR-AUC.

Although XGBoost achieved higher precision, it missed a larger proportion of actual spam messages.

Logistic Regression was therefore selected as the primary model because it provides a better balance between detecting spam and minimizing false positives.

The XGBoost implementation is retained for comparison.
