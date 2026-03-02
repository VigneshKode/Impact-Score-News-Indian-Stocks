import requests
from bs4 import BeautifulSoup
import pandas as pd
from src.preprocessing import clean_text

def scrape_google_news(keyword):
    """
    Scrapes Google News for a given search query.
    Returns a pandas DataFrame of headlines.
    """
    url = f"https://news.google.com/search?q={keyword}+when:7d&tbm=nws"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
    response = requests.get(url, headers=headers)

    if response.status_code == 200:
        soup = BeautifulSoup(response.content, 'html.parser')
        news_results = soup.find_all('a', class_='JtKRv')
        headlines = []
        for result in news_results:
            title = result.get_text()
            headlines.append(title)
        return pd.DataFrame(headlines, columns=['Headline'])
    else:
        print("Failed to retrieve search results.")
        return None

def calculate_impact_score(positivescore, negativescore):
    """
    Calculates the impact score based on sentiment counts.
    Returns:
        float: Normalized impact score from 0 to 100.
    """
    if positivescore + negativescore == 0:
        return 0.0

    # Impact score calculation: ((P-N)/(P+N)*100)
    impact_score_raw = (((positivescore - negativescore) / (positivescore + negativescore)) * 100)

    # Normalize impact score from a -100 to 100 scale to 0 to 100
    # Formula: ((score - min) / (max - min)) * output_scale_max
    normalized_score = ((impact_score_raw - (-100)) / (100 - (-100))) * 100

    return round(normalized_score, 2)

def generate_stock_impact_analysis(keyword, model, vectorizer):
    """
    Scrapes news for a keyword, predicts sentiment, and calculates impact score.
    Returns:
        float: Impact score.
        pandas.DataFrame: DataFrame with headlines and predicted sentiment.
    """
    df_news = scrape_google_news(keyword)
    if df_news is None or df_news.empty:
        return 0.0, None

    # Preprocess headlines
    df_news['cleaned_text'] = df_news['Headline'].apply(clean_text)

    # Vectorization and Prediction
    X_news = vectorizer.transform(df_news['cleaned_text'])
    y_pred = model.predict(X_news)
    df_news['Predicted_Sentiment'] = y_pred

    # Count sentiments
    sentiment_counts = df_news['Predicted_Sentiment'].value_counts()
    positivescore = sentiment_counts.get('POSITIVE', 0)
    negativescore = sentiment_counts.get('NEGATIVE', 0)

    # Calculate score
    impact_score = calculate_impact_score(positivescore, negativescore)

    return impact_score, df_news
