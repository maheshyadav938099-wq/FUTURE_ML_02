# Task 2: Customer Support Ticket Classification & Priority Tagging

**Internship:** Future Interns — Machine Learning Track (`FUTURE_ML_02`)

**Author:** Mahesh Yadav (`maheshyadav938099-wq`)

## 📌 Project Overview

Customer support teams handle high volumes of incoming tickets daily, where manual triage leads to slower response times and delayed resolution for critical issues. This project builds an automated **NLP & Machine Learning classification system** that analyzes support ticket subjects and descriptions to predict both the **Ticket Category** (`Ticket Type`) and **Priority Level** (`Ticket Priority`), enabling faster and smarter routing.

## 📊 Dataset

* **Name:** Customer Support Ticket Dataset

* **Source:** Kaggle — Suraj (`suraj520`)

* **File Used:** `customer_support_tickets.csv`

* **Key Fields Used:** `Ticket Subject`, `Ticket Description`, `Ticket Type`, and `Ticket Priority`.

## 🛠️ Tech Stack & Libraries

* **Language:** Python

* **Environment:** Jupyter Lab

* **NLP & Text Processing:** NLTK (`stopwords`, `WordNetLemmatizer`), Regex (`re`)

* **Data Manipulation:** Pandas, NumPy

* **Visualization:** Matplotlib, Seaborn

* **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, evaluation metrics)

## ⚙️ Methodology & Workflow

1. **Data Cleaning & Preparation**

   * Standardized column names and removed rows with missing text or target labels.

   * Combined `Ticket Subject` and `Ticket Description` into a single `Full_Text` feature for richer context.

2. **NLP Text Preprocessing**

   * Lowercased text and stripped punctuation/numbers using regular expressions.

   * Tokenized text, removed English stopwords, and applied lemmatization via `WordNetLemmatizer`.

3. **Feature Extraction (TF-IDF)**

   * Vectorized cleaned text using `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` to capture both unigrams and bigrams.

4. **Stratified Train/Test Split**

   * Used an **80% / 20% stratified split** for both Category and Priority targets to preserve class distributions.

5. **Model Training & Evaluation**

   * Trained two separate `LogisticRegression(max_iter=1000, random_state=42)` models:

     * **Model 1:** Ticket Category (`Ticket Type`) Classifier

     * **Model 2:** Ticket Priority (`Ticket Priority`) Classifier

   * Evaluated using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrices**.

## 📈 Model Evaluation Results

> *Note: Replace the bracketed values below with the exact output printed in Step 6 of your notebook.*

| Model | Target Variable | Accuracy | Notes | 
| ----- | ----- | ----- | ----- | 
| **Category Classifier** | `Ticket Type` | `[Insert Accuracy]` | Check classification report for per-class F1 | 
| **Priority Classifier** | `Ticket Priority` | `[Insert Accuracy]` | Check classification report for per-class F1 | 

## 📉 Visual Outputs

### Ticket Category Confusion Matrix

### Ticket Priority Confusion Matrix

## 🧪 Live Prediction Function

The notebook includes a reusable `predict_ticket(subject, description)` function that preprocesses a new incoming ticket, transforms it via the fitted TF-IDF vectorizer, and returns both the predicted **Category** and **Priority**.

## 📂 Repository Structure

```
FUTURE_ML_02/
├── task2_ticket_classification.ipynb   # Complete NLP pipeline, modeling & evaluation
├── category_confusion_matrix.png       # Confusion matrix for Ticket Type predictions
├── priority_confusion_matrix.png       # Confusion matrix for Ticket Priority predictions
└── README.md                           # Project documentation

```

## 🚀 How to Run Locally

1. Clone this repository:

   ```
   git clone https://github.com/maheshyadav938099-wq/FUTURE_ML_02.git
   cd FUTURE_ML_02
   
   ```

2. Install required packages:

   ```
   pip install pandas numpy matplotlib seaborn scikit-learn nltk jupyterlab
   
   ```

3. Place `customer_support_tickets.csv` inside the folder.

4. Launch Jupyter Lab and run all cells in `task2_ticket_classification.ipynb`:

   ```
   jupyter lab
   
   ```

## 🔮 Future Improvements

* Benchmark `LogisticRegression` against **LinearSVC**, **MultinomialNB**, and **Random Forest**.

* Add rule-based urgency keywords (e.g., *"urgent"*, *"outage"*, *"charged twice"*) as a hybrid layer for priority tagging.

* Deploy a lightweight **Streamlit** web app for real-time ticket triage by support agents.

*Built as part of the **Future Interns Machine Learning Internship**.*