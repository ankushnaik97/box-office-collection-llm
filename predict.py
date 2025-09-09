import pickle
import numpy as np
import os
import sys

class MovieBoxOfficePredictor:
    def __init__(self):
        self.models_loaded = False
        self.model1 = None
        self.model2 = None
        
    def load_models(self):
        try:
            with open('models/model_option1.pkl', 'rb') as f:
                self.model1 = pickle.load(f)
            
            with open('models/model_option2.pkl', 'rb') as f:
                self.model2 = pickle.load(f)
            
            self.models_loaded = True
            return True
        except FileNotFoundError:
            print("Model files not found. Please run train_models.py first.")
            return False
    
    def predict_option1(self, opening_day, opening_weekend):
        if not self.models_loaded:
            if not self.load_models():
                return None
        
        features = np.array([[opening_day, opening_weekend]])
        prediction = self.model1.predict(features)
        return prediction[0]
    
    def predict_option2(self, opening_day, opening_weekend, end_of_week1):
        if not self.models_loaded:
            if not self.load_models():
                return None
        
        features = np.array([[opening_day, opening_weekend, end_of_week1]])
        prediction = self.model2.predict(features)
        return prediction[0]

def main():
    predictor = MovieBoxOfficePredictor()
    
    print("Movie Box Office Prediction CLI")
    print("===============================")
    
    while True:
        print("\nOptions:")
        print("1. Predict using Opening Day and Opening Weekend")
        print("2. Predict using Opening Day, Opening Weekend, and End of Week 1")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            try:
                opening_day = float(input("Enter Opening Day collection (in Cr): "))
                opening_weekend = float(input("Enter Opening Weekend collection (in Cr): "))
                
                prediction = predictor.predict_option1(opening_day, opening_weekend)
                if prediction is not None:
                    print(f"\nPredicted Lifetime Collection: {prediction:.2f} Cr")
            except ValueError:
                print("Please enter valid numbers.")
        
        elif choice == '2':
            try:
                opening_day = float(input("Enter Opening Day collection (in Cr): "))
                opening_weekend = float(input("Enter Opening Weekend collection (in Cr): "))
                end_of_week1 = float(input("Enter End of Week 1 collection (in Cr): "))
                
                prediction = predictor.predict_option2(opening_day, opening_weekend, end_of_week1)
                if prediction is not None:
                    print(f"\nPredicted Lifetime Collection: {prediction:.2f} Cr")
            except ValueError:
                print("Please enter valid numbers.")
        
        elif choice == '3':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    # Check if models exist, if not train them
    if not os.path.exists('models/model_option1.pkl') or not os.path.exists('models/model_option2.pkl'):
        print("Models not found. Training models first...")
        try:
            from train_models import train_models
            success = train_models()
            if not success:
                sys.exit(1)
            print("\n" + "="*50)
        except Exception as e:
            print(f"Error training models: {e}")
            print("Please check your data file and try again.")
            sys.exit(1)
    
    main()