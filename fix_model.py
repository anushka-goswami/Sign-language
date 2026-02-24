# fix_model.py - Fix model compatibility issues

import os
import pickle
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

def check_model_compatibility():
    """Check if the current model can be loaded"""
    model_path = "models/gesture_model.pkl"
    
    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        return False
    
    print("🔍 Checking model compatibility...")
    
    # Try different loading methods
    methods = [
        ("Standard pickle", lambda: pickle.load(open(model_path, "rb"))),
        ("Latin1 encoding", lambda: pickle.load(open(model_path, "rb"), encoding='latin1')),
        ("Bytes encoding", lambda: pickle.load(open(model_path, "rb"), encoding='bytes')),
    ]
    
    for method_name, method_func in methods:
        try:
            model = method_func()
            print(f"✅ {method_name} succeeded!")
            
            # Test if model can make predictions
            try:
                # Test with dummy data (126 features)
                dummy_data = np.random.random((1, 126))
                prediction = model.predict(dummy_data)
                print(f"✅ Model prediction test successful: {prediction[0]}")
                return True
            except Exception as e:
                print(f"⚠️ Model prediction test failed: {e}")
                return False
                
        except Exception as e:
            print(f"❌ {method_name} failed: {e}")
    
    return False

def retrain_model():
    """Retrain the model to fix compatibility issues"""
    print("\n🔄 Retraining model to fix compatibility issues...")
    
    # Check if training data exists
    csv_path = "data/gestures.csv"
    if not os.path.exists(csv_path):
        print("❌ Training data not found!")
        print("Please run collect_data.py first to collect training data")
        return False
    
    try:
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
        
        # Load dataset
        print("📂 Loading dataset...")
        data = pd.read_csv(csv_path)
        
        # Split features (X) and labels (y)
        X = data.drop("label", axis=1)
        y = data["label"].astype(str)
        
        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train RandomForest Classifier
        print("🤖 Training model...")
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ Model trained with accuracy: {acc*100:.2f}%")
        
        # Save model using joblib (more compatible than pickle)
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/gesture_model.pkl")
        print("💾 Model saved using joblib (more compatible)")
        
        return True
        
    except Exception as e:
        print(f"❌ Error retraining model: {e}")
        return False

def main():
    print("🔧 Model Compatibility Fixer")
    print("=" * 40)
    
    # Check current model
    if check_model_compatibility():
        print("\n✅ Your current model is working correctly!")
        print("You can now run:")
        print("  python main_simple.py")
        print("  or")
        print("  python main_improved.py")
        return
    
    print("\n❌ Model compatibility issues detected!")
    
    # Ask user if they want to retrain
    print("\nWould you like to retrain the model to fix compatibility issues?")
    print("This will create a new, compatible model file.")
    
    try:
        response = input("Enter 'y' to retrain, or any other key to skip: ").lower().strip()
        
        if response == 'y':
            if retrain_model():
                print("\n🎉 Model retrained successfully!")
                print("You can now run:")
                print("  python main_auto.py")
                
            else:
                print("\n❌ Failed to retrain model. Please check your training data.")
        else:
            print("\n⚠️ Skipping retraining. You may need to:")
            print("1. Use a different Python version")
            print("2. Retrain the model manually")
            print("3. Check if your training data is compatible")
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Operation cancelled by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")

if __name__ == "__main__":
    main()




