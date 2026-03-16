# AI Fake News Detector

## Project Overview
This project is a machine learning system that predicts whether a news article is Fake or Real using Natural Language Processing (NLP). 

## Architecture
1. **Data Preprocessing**: News text is tokenized, lowercased, and stopwords are removed using NLTK.
2. **Vectorization**: The cleaned text is converted into numerical features using Scikit-Learn's TF-IDF Vectorizer.
3. **Model**: A Logistic Regression model is trained on the vectorized dataset.
4. **Web Interface**: A Streamlit application allows users to enter custom news articles and predict their authenticity.

## Installation Steps

1. Clone or download this repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the NLTK data required for preprocessing:
   ```bash
   python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
   ```
4. Download the [Fake and Real News Dataset from Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (or similar) and place it as `news.csv` in the `data/` folder. The dataset should contain at least two columns: `text` and `label` (where label can be 'FAKE' or 'REAL', or binary). Note: You might need to preprocess Kaggle's specific Fake/True CSVs into a single `news.csv` with a text and label column.

## How to train the model
If you have your dataset in the `data/` directory, you can train the model from the project root:
```bash
python src/train_model.py
```
This will save the trained model and vectorizer into the `model/` directory.

## How to run the Streamlit app
After the model has been trained, run the Streamlit app:
```bash
streamlit run app.py
```

## Example Screenshots
*(Add screenshots of your working Streamlit application here)*
