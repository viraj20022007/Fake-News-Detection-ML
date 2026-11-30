# 📰 Fake News Detection Using Machine Learning

A Machine Learning-based project that classifies news articles as **Fake or Real** using Python and Natural Language Processing (NLP).

## 🚀 Project Overview

The goal of this project is to identify potentially misleading news articles by applying text preprocessing, feature extraction and machine learning classification algorithms.

The system processes news content, converts text into numerical features using TF-IDF and applies trained machine learning models to predict whether a news article is Fake or Real.

## ✨ Features

- Fake and Real News Classification
- Text Preprocessing and Cleaning
- TF-IDF Feature Extraction
- Multiple Machine Learning Algorithms
- Model Performance Evaluation
- Confusion Matrix Visualization
- Prediction on New News Articles

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- TF-IDF Vectorization
- Matplotlib
- Joblib

## 🤖 Machine Learning Algorithms

The project implements and compares the following algorithms:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Machine (SVM)

## 📂 Project Structure

```text
Fake-News-Detection-ML/
│
├── Dataset/
│   └── README.md
│
├── main.py
├── train.py
├── predict.py
├── utils.py
├── download_nltk.py
├── requirements.txt
│
├── model.pkl
├── vectorizer.pkl
│
├── confusion_matrix.png
├── model_accuracy.png
├── dataset_distribution.png
│
├── .gitignore
└── README.md
```

## 📊 Dataset

This project requires two CSV files:

- `Fake.csv` – Fake news articles.
- `True.csv` – Real news articles.

**Note:** Dataset files are not included in this repository because of their large file sizes.

### Dataset Setup

1. Obtain the Fake and True news datasets from their original source.
2. Extract the downloaded CSV files.
3. Create a folder named `Dataset` in the project directory.
4. Place both CSV files inside the Dataset folder.

Expected structure:

```text
Dataset/
├── Fake.csv
└── True.csv
```

Refer to [`Dataset/README.md`](Dataset/README.md) for additional instructions.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/viraj20022007/Fake-News-Detection-ML.git
```

### 2. Navigate to the project directory

```bash
cd Fake-News-Detection-ML
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download required NLTK resources

```bash
python download_nltk.py
```

### 5. Run the project

```bash
python main.py
```
### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download required NLTK resources

```bash
python download_nltk.py
```

### 5. Add the required datasets

Place `

## 📈 Model Evaluation

### 1. Model Accuracy Comparison
![Model Accuracy](model_accuracy.png)

### 2. Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### 3. Dataset Distribution
![Dataset Distribution](dataset_distribution.png)
