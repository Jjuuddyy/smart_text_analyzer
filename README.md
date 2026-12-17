# Smart Text Sentiment Analysis
A Python text classification project built in Google Colab to analyze input text and classify its sentiment as Positive, Negative, or Neutral.
## Overview
This project explores two approaches for sentiment classification:
- **Rule-Based Analysis (SentimentAnalyzer):** Checks text against predefined positive and negative keywords.
- **Machine Learning Model (SmartSentimentAnalyzer):** Uses CountVectorizer and LogisticRegression trained on sample sentences to predict sentiment.
- **Text Preprocessing (TextCleaner):** Normalizes text (such as converting input to lowercase) before processing.

## Tech Stack
- **Language:** Python
- **Environment:** Google Colab / Jupyter Notebook
- **Libraries:** scikit-learn (CountVectorizer, LogisticRegression)
## How to Run
Open Smart_text_analysis.ipynb in **Google Colab** or **Jupyter Notebook**.
Run the cells sequentially from top to bottom.
Test the classes with sample input texts.
## Future Improvements
- Expand the training dataset to improve generalization and accuracy on unseen phrases.
- Add support for larger and more diverse text samples.
