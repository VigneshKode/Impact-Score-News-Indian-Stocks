# News Sentiment Impact Score for Indian Stocks

![Project Banner](assets/images/banner.png)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Machine Learning](https://img.shields.io/badge/ML-Sentiment--Analysis-green.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Project Title
**News Sentiment Analysis and Impact Score Calculation for Indian Stock Markets**

## Project Overview
This project leverages Machine Learning to analyze the sentiment of financial news headlines related to Indian stocks. By scraping real-time news data from Google News and applying a robust ensemble sentiment classifier, it calculates an "Impact Score" that quantificationally represents the current market sentiment towards a specific stock or keyword.

The core objective is to provide investors with a data-driven metric derived from news trends over the past 7 days, helping them understand potential market movements driven by sentiment.

## Key Features
- **Real-time News Scraper**: Automated scraping of Google News headlines for any Indian stock keyword using BeautifulSoup.
- **Ensemble Sentiment Classifier**: Combines several models (SVM, Naive Bayes, Random Forest, AdaBoost) with **Soft Voting** for higher prediction reliability.
- **Text Preprocessing Pipeline**: Advanced NLP pipeline including tokenization, stopword removal, and lemmatization.
- **Impact Score Model**: A specialized normalization formula that converts raw sentiment frequency into a clean 0-100 impact scale.
- **Production-Ready Structure**: Modularized Python codebase following industry standards.

## Tech Stack
- **Languages**: Python
- **NLP**: NLTK, BeautifulSoup4, re
- **Machine Learning**: Scikit-learn (SVM, NB, RF, AdaBoost, VotingClassifier)
- **Data Analysis**: Pandas, Numpy
- **Visualization**: Matplotlib, Seaborn
- **Development Tools**: Jupyter Notebook, Joblib (Model Persistence)

## Model Performance
The sentiment analysis model achieves a robust **84% accuracy** on the tested dataset of financial news.

| Model Component      | Precision | Recall | F1-Score | Support |
|----------------------|-----------|--------|----------|---------|
| NEGATIVE             | 0.84      | 0.84   | 0.84     | 1000    |
| POSITIVE             | 0.84      | 0.84   | 0.84     | 1000    |
| **Ensemble Average** | **0.84**  | **0.84**| **0.84** | **2000**|

*Note: Performance validated using an 80/20 train-test split with stratified sampling.*

## Impact Score Calculation
The impact score represents the weighted sentiment of news over the last 7 days.

1. **Calculate Raw Score**:
   $$Score_{raw} = \left(\frac{P - N}{P + N}\right) \times 100$$
   *(Where P = Count of Positive Headlines, N = Count of Negative Headlines)*

2. **Normalize to 0-100 Scale**:
   $$Impact Score = \left(\frac{Score_{raw} - (-100)}{100 - (-100)}\right) \times 100$$

This provides a clear metric:
- **75+**: Very Positive Impact
- **50**: Neutral Impact
- **<25**: Significant Negative Impact

## Project Structure
```bash
impact-score-news-indian-stocks/
│
├── README.md               # Project documentation
├── requirements.txt        # Dependencies
├── .gitignore              # Files to ignore in Git
│
├── notebook/               # Experimental analysis
│   └── News_Sentiment_Score.ipynb
│
├── report/                 # Formal project documentation
│   └── IDP_REPORT.pdf
│
├── src/                    # Modular source code
│   ├── preprocessing.py    # NLP cleaning logic
│   ├── models.py           # Model training & prediction
│   ├── impact_score.py     # Scraping & score calculation
│
└── assets/                 # Brand assets
    └── images/             # Visualizations and project images
```

## How to Run the Project
1. **Clone the repository**:
   ```bash
   git clone https://github.com/vignesh/impact-score-news-indian-stocks.git
   cd impact-score-news-indian-stocks
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model**:
   If you have the dataset (e.g., `News_sentiment_Jan2017_to_Apr2021.csv`), place it in the root or a dedicated data folder and run:
   ```bash
   python main.py --train News_sentiment_Jan2017_to_Apr2021.csv
   ```
   *This will save `ensemble_model.pkl` and `tfidf_vectorizer.pkl` for evaluation.*

4. **Analyze a Stock (CLI)**:
   Once the model is trained, get the sentiment impact score for any query (e.g., "Reliance", "Tata Motors"):
   ```bash
   python main.py --query "Tata Motors"
   ```

5. **Advanced Library Usage**:
   You can also import the `src` modules into your own Python scripts:
   ```python
   from src.models import load_model_and_vectorizer
   from src.impact_score import generate_stock_impact_analysis

   # Load pre-trained model
   model, vectorizer = load_model_and_vectorizer()

   # Analyze a stock
   score, analysis_df = generate_stock_impact_analysis("HDFC Bank", model, vectorizer)
   print(f"Impact Score: {score}")
   ```

## Future Improvements
- [ ] Implement Transformer-based models (BERT, RoBERTa) for contextual sentiment.
- [ ] Add support for Hindi and other regional news headlines.
- [ ] Integrate with stock price API (Yahoo Finance) for correlation analysis.
- [ ] Deploy as a real-time web dashboard using Streamlit.

## Authors
- **Vignesh** - [GitHub](https://github.com/vignesh) | [LinkedIn](https://linkedin.com/in/vignesh)

License: [MIT](LICENSE)
