# test_model.py - Test script to verify model functionality

import pickle
import numpy as np
import os

def test_model():
    """Test if the model can load and make predictions"""
    
    # Check if model file exists
    model_path = "models/gesture_model.pkl"
    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        print("Please run train_model.py first to create the model")
        return False
    
    try:
        # Load model
        print("📂 Loading model...")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        print("✅ Model loaded successfully")
        
        # Check model type
        print(f"📊 Model type: {type(model).__name__}")
        
        # Check if model has predict method
        if hasattr(model, 'predict'):
            print("✅ Model has predict method")
        else:
            print("❌ Model missing predict method")
            return False
        
        # Test with dummy data (126 features as expected by training)
        print("🧪 Testing with dummy data...")
        dummy_data = np.random.random((1, 126))  # 126 features (63 per hand × 2)
        
        try:
            prediction = model.predict(dummy_data)
            print(f"✅ Prediction successful: {prediction[0]}")
            
            # Test multiple predictions
            multiple_data = np.random.random((5, 126))
            predictions = model.predict(multiple_data)
            print(f"✅ Multiple predictions: {predictions}")
            
            return True
            
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            return False
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def check_training_data():
    """Check if training data exists and has correct format"""
    
    csv_path = "data/gestures.csv"
    if not os.path.exists(csv_path):
        print("❌ Training data not found!")
        print("Please run collect_data.py first to collect training data")
        return False
    
    try:
        import pandas as pd
        data = pd.read_csv(csv_path)
        
        print(f"✅ Training data found: {len(data)} samples")
        print(f"📊 Data shape: {data.shape}")
        
        # Check if we have the expected 126 features + 1 label column
        if data.shape[1] == 127:  # 126 features + 1 label
            print("✅ Data format correct (126 features + label)")
        else:
            print(f"⚠️ Unexpected data format: {data.shape[1]} columns (expected 127)")
        
        # Show unique labels
        unique_labels = data['label'].unique()
        print(f"🏷️ Unique labels: {sorted(unique_labels)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error reading training data: {e}")
        return False

def main():
    print("🔍 Testing Sign to Speech System")
    print("=" * 40)
    
    # Test training data
    print("\n📁 Checking training data...")
    data_ok = check_training_data()
    
    # Test model
    print("\n🤖 Testing model...")
    model_ok = test_model()
    
    print("\n" + "=" * 40)
    if data_ok and model_ok:
        print("✅ All tests passed! System should work correctly.")
        print("\n💡 To use the system:")
        print("   1. Run: python main_improved.py")
        print("   2. Show your hands to the camera")
        print("   3. Press 'S' to add detected letters")
        print("   4. Press 'P' to speak the sentence")
    else:
        print("❌ Some tests failed. Please check the issues above.")
        
        if not data_ok:
            print("\n🔧 To fix training data issues:")
            print("   1. Run: python collect_data.py")
            print("   2. Collect samples for each letter (A-Z)")
            print("   3. Press 'r' to start/stop recording")
            
        if not model_ok:
            print("\n🔧 To fix model issues:")
            print("   1. Ensure training data exists")
            print("   2. Run: python train_model.py")

if __name__ == "__main__":
    main()
