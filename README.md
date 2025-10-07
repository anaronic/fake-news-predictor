# Fake News Prediction  

This project implements a machine learning pipeline to classify news articles as real or fake using natural language processing and logistic regression.  

---

## Dataset  

The dataset is sourced from Kaggle and can be accessed here:  
👉 [**Fake and Real News Dataset on Kaggle**](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

It consists of two CSV files:  
- **True.csv** — Real news articles  
- **Fake.csv** — Fake news articles  

Each article has the following fields:  
- **id**: Unique article identifier  
- **title**: Title of the article  
- **author**: Article’s author  
- **text**: Full article text (may be incomplete)  
- **label**: Target label; `1` for fake, `0` for real  

---

## Workflow and Methodology  

### 1. **Importing Dependencies**  
The project uses:  
- `numpy`  
- `pandas`  
- `re` (regex)  
- `nltk` (for NLP)  
- `scikit-learn` (for machine learning)

---

### 2. **Data Loading and Preparation**  
- Both real and fake news datasets are loaded and labeled (`0` for real, `1` for fake`).  
- The two dataframes are concatenated.  
- Missing values are replaced with empty strings for uniformity.  

---

### 3. **Text Preprocessing**  
- The `content` field is stemmed using NLTK’s **Porter Stemmer**.  
- Special characters and stop words are removed.  
- All text is converted to lowercase.  
- This results in cleaner, standardized inputs for the model.  

---

### 4. **Feature Extraction (TF-IDF)**  
- The processed text is converted into numerical features using scikit-learn’s `TfidfVectorizer`.  
- Each document is transformed into a feature vector based on word importance (TF-IDF score).  

---

### 5. **Splitting Dataset**  
- The data is split into training and test sets (`80/20` split).  
- Stratified sampling ensures balanced class representation.  

---

### 6. **Model Training**  
- A **Logistic Regression** model is trained on the vectorized data.  
- Model performance is evaluated on both training and test data using accuracy scores.  

---

### 7. **Prediction**  
- The trained model can predict whether a new article is **real** or **fake** using its TF-IDF features.  

---

## Usage  

1. Clone or download the project notebook.  
2. Ensure required packages are installed:  
   ```bash
   pip install pandas numpy nltk scikit-learn kagglehub
   ```  
3. Run the notebook cells in order.  
4. Download or provide the `True.csv` and `Fake.csv` files from the Kaggle dataset.  
5. Use the trained model’s `.predict()` method on processed article text to classify new or unseen articles.  

---

## Notes  

- Text preprocessing includes punctuation removal, lowercasing, stopword removal, and stemming for better generalization.  
- `TfidfVectorizer` captures word importance relative to its frequency across all documents.  
- Accuracy on both train and test sets is monitored to detect overfitting or underfitting.  
- Model performance can be improved with additional preprocessing, parameter tuning, or using advanced NLP models.  

---

_This README includes the dataset link for easy access and provides a clear understanding of the project workflow and implementation._
