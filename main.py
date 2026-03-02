import argparse
from src.models import train_ensemble_model, create_vectorizer, get_performance_report, save_model_and_vectorizer, load_model_and_vectorizer
from src.impact_score import generate_stock_impact_analysis
import pandas as pd
import os

def main():
    parser = argparse.ArgumentParser(description="News Sentiment & Impact Score for Indian Stocks")
    parser.add_argument("--query", type=str, help="Stock name or keyword to analyze (e.g., 'HDFC Bank')")
    parser.add_argument("--train", type=str, help="Path to CSV dataset for training (optional)")
    
    args = parser.parse_args()

    # Load or Train Model
    if args.train:
        print(f"--- Training Model using {args.train} ---")
        if not os.path.exists(args.train):
            print(f"Error: Dataset {args.train} not found.")
            return
            
        df = pd.read_csv(args.train)
        # Simple sampling logic as seen in notebook
        df_pos = df[df.sentiment == 'POSITIVE'].head(5000)
        df_neg = df[df.sentiment == 'NEGATIVE'].tail(5000)
        df_final = pd.concat([df_pos, df_neg], axis=0)
        
        from src.preprocessing import clean_text
        print("Preprocessing data...")
        df_final['cleaned_text'] = df_final['Title'].apply(clean_text)
        
        vectorizer = create_vectorizer()
        X = vectorizer.fit_transform(df_final['cleaned_text'])
        y = df_final['sentiment']
        
        print("Fitting Ensemble Model...")
        model = train_ensemble_model(X, y)
        
        save_model_and_vectorizer(model, vectorizer)
        print("Model and Vectorizer saved to root directory.")

    if args.query:
        print(f"--- Analyzing Sentiment for: {args.query} ---")
        try:
            model, vectorizer = load_model_and_vectorizer()
        except FileNotFoundError:
            print("Error: Pre-trained model not found. Use --train [dataset.csv] first.")
            return
            
        score, analysis_df = generate_stock_impact_analysis(args.query, model, vectorizer)
        
        if analysis_df is not None:
            print("\nRecent News Headlines & Predicted Sentiment:")
            print(analysis_df[['Headline', 'Predicted_Sentiment']].head(10))
            print(f"\nFINAL IMPACT SCORE: {score}/100")
            
            if score > 75:
                print("Market Sentiment: Strongly Bullish")
            elif score > 50:
                print("Market Sentiment: Moderately Bullish")
            elif score > 25:
                print("Market Sentiment: Moderately Bearish")
            else:
                print("Market Sentiment: Strongly Bearish")
        else:
            print("No recent news found for this keyword.")

    if not args.train and not args.query:
        parser.print_help()

if __name__ == "__main__":
    main()
