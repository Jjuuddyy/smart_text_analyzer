# Smart Text Sentiment Analysis
A Python text classification project built in Google Colab to analyze input text and classify its sentiment as Multi-class emotion classification.
## Overview
This project explores two approaches for sentiment classification:
- **Rule-Based Analysis (SentimentAnalyzer):** Checks text against predefined positive and negative keywords.
- **Machine Learning Model (SmartSentimentAnalyzer):** Uses CountVectorizer and LogisticRegression trained on sample sentences to predict sentiment.
- **Text Preprocessing (TextCleaner):** Normalizes text (such as converting input to lowercase) before processing.
## Tech Stack
- **Language:** Python
- **Environment:** Google Colab / Jupyter Notebook
- **Libraries:** scikit-learn (`Pipeline`, `CountVectorizer`, `TfidfVectorizer`, `LogisticRegression`, `LinearSVC`, `MultinomialNB`), pandas

## Model Comparison & Findings
- Upgraded from the initial manual setup to `emotion_sentimen_dataset.csv` (~839K rows), evaluated on a stratified 40,000-row subset (32,000 train / 8,000 test) using `Accuracy` and `F1-weighted`.
- **Limitation:** Due to class imbalance (`neutral` dominance), the best model still leans toward `neutral` on short or indirect positive phrases (e.g., `nice work`, `best of luck`, `I admire...`), while performing reliably on explicit emotions (`happy birthday` → `happiness`, `i am so angry` → `anger`).

## Future Improvements
- Handle class imbalance (e.g., `class_weight='balanced'` or resampling) and scale beyond the 40K subset.
- Add slang/abbreviation normalization and evaluate `classification_report` / confusion matrix per emotion class.
- Benchmark transformer models (e.g., BERT/RoBERTa) and add multilingual/Arabic dialect support (e.g., AraBERT or XLM-RoBERTa).


