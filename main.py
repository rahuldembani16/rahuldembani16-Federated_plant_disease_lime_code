import os
import sys
import config
from predict_and_explain import predict_and_explain

def main():
    """
    Main entry point for the plant disease detection application
    """
    # Check if model directory exists
    if not os.path.exists(config.CNN_MODEL_PATH):
        os.makedirs(config.CNN_MODEL_PATH, exist_ok=True)
        print("[WARNING] Model directory not found. Creating it.")
    
    # Check if model exists (either in pickle or h5 format)
    model_path = os.path.join(config.CNN_MODEL_PATH, config.MODEL_FILE)
    best_model_path = os.path.join(config.CNN_MODEL_PATH, config.BEST_MODEL_FILE)
    
    if not os.path.exists(model_path) and not os.path.exists(best_model_path):
        print("[ERROR] No model files found. Please train the model first using train.py")
        return
        
    # Prefer the pickle model for compatibility
    if os.path.exists(model_path):
        print(f"[INFO] Using model: {model_path}")
    else:
        print(f"[WARNING] Pickle model not found, but H5 model exists. The system will try to use it.")
        model_path = best_model_path
    
    # Get image path from command line or prompt user
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter the image file path: ")
    
    # Validate image path
    if not os.path.exists(image_path):
        print(f"[ERROR] Image file not found: {image_path}")
        return
    
    # Predict disease and generate explanation
    success, result = predict_and_explain(image_path, model_path)
    
    if not success:
        print(f"[ERROR] {result}")
    else:
        print("\nPrediction and explanation completed successfully!")
        print(f"Predicted disease: {result}")
        print("Check the 'images' directory for visualization results.")

if __name__ == "__main__":
    main()