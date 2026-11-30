# 📰 Fake News Detection using Machine Learning

A Machine Learning-based application that classifies news articles as **Fake or Real** using Python and Natural Language Processing (NLP).

## 🚀 Project Overview

The project aims to identify potentially misleading news articles by applying text preprocessing, feature extraction and machine learning classification algorithms.

## ✨ Features

- Fake and Real news classification
- Text preprocessing and cleaning
- TF-IDF feature extraction
- Multiple machine learning algorithms
- Model performance evaluation
- Confusion matrix visualization
- Prediction on new news articles

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- TF-IDF
- Matplotlib
- Joblib

## 🤖 Machine Learning Algorithms

The project implements:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear Support Vector Machine (SVM)

## 📂 Project Structure

```text
Fake-News-Detection-ML/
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
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/viraj20022007/Fake-News-Detection-ML.git
```

Navigate to the project directory:

```bash
cd Fake-News-Detection-ML
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download required NLTK resources:

```bash
python download_nltk.py
```

## ▶️ Running the Project

Run the application:

```bash
python main.py
```

For predictions, use:

```bash
python predict.py
```

## 📊 Results

The project includes visualizations of:

- Model accuracy comparison
- Confusion matrix
- Dataset distribution

## 👨‍💻 Author

**Viraj Kondhalkar**

Computer Science Student | Aspiring AI/ML Developer

GitHub: https://github.com/viraj20022007

---

⭐ If you find this project interesting, consider giving it a star!
