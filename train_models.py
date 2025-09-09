import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Load and preprocess data
def load_data():
    # If CSV doesn't exist, parse the data
    if not os.path.exists('data/movies-data.csv'):
        from utils.data_parser import parse_movie_data_from_docx, parse_movie_data_from_text
        
        # Try to parse from DOCX first
        try:
            df = parse_movie_data_from_docx('data/movies-data.docx')
            print(f"Parsed {len(df)} movies from DOCX file")
        except Exception as e:
            print(f"Error parsing DOCX: {e}")
            # Fall back to text parsing
            try:
                with open('data/movies-data.txt', 'r', encoding='utf-8') as file:
                    text_data = file.read()
                df = parse_movie_data_from_text(text_data)
                print(f"Parsed {len(df)} movies from text file")
            except Exception as e2:
                print(f"Error parsing text file: {e2}")
                raise Exception("Could not parse movie data from either DOCX or text file")
        
        df.to_csv('data/movies-data.csv', index=False)
    else:
        df = pd.read_csv('data/movies-data.csv')
    
    return df

def train_models():
    df = load_data()
    
    # Check if we have enough data
    if len(df) < 10:
        raise ValueError("Not enough data to train models. Please check your data file.")
    
    print(f"Training models with {len(df)} movies...")
    
    # Option 1: Predict using opening_day and opening_weekend
    X1 = df[['opening_day', 'opening_weekend']]
    y1 = df['lifetime']
    
    # Option 2: Predict using opening_day, opening_weekend, and end_of_week1
    X2 = df[['opening_day', 'opening_weekend', 'end_of_week1']]
    y2 = df['lifetime']
    
    # Split data
    X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)
    X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)
    
    # Train models
    model1 = RandomForestRegressor(n_estimators=100, random_state=42)
    model1.fit(X1_train, y1_train)
    
    model2 = RandomForestRegressor(n_estimators=100, random_state=42)
    model2.fit(X2_train, y2_train)  # Fixed: using y2_train instead of y2_test
    
    # Evaluate models
    y1_pred = model1.predict(X1_test)
    y2_pred = model2.predict(X2_test)
    
    print("Model 1 (Opening Day + Weekend) Performance:")
    print(f"MAE: {mean_absolute_error(y1_test, y1_pred):.2f} Cr")
    print(f"R²: {r2_score(y1_test, y1_pred):.4f}")
    
    print("\nModel 2 (Opening Day + Weekend + Week 1) Performance:")
    print(f"MAE: {mean_absolute_error(y2_test, y2_pred):.2f} Cr")
    print(f"R²: {r2_score(y2_test, y2_pred):.4f}")
    
    # Save models
    with open('models/model_option1.pkl', 'wb') as f:
        pickle.dump(model1, f)
    
    with open('models/model_option2.pkl', 'wb') as f:
        pickle.dump(model2, f)
    
    print("\nModels trained and saved successfully!")
    return True

if __name__ == "__main__":
    try:
        train_models()
    except Exception as e:
        print(f"Error training models: {e}")
        print("Please check your data file format.")