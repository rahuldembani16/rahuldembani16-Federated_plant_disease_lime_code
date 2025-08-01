import numpy as np
import pickle
import cv2
import os
from datetime import datetime

import config
from visualization import save_input_image
from explainer import explain_prediction

def load_model(model_path=None):
    """
    Load the trained model from disk
    """
    if model_path is None:
        model_path = os.path.join(config.CNN_MODEL_PATH, config.MODEL_FILE)
        
    try:
        # Check file extension to determine loading method
        if model_path.endswith('.pkl'):
            # Load pickle model
            model = pickle.load(open(model_path, 'rb'))
        elif model_path.endswith('.h5'):
            # Load h5 model
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
        else:
            raise Exception(f"Unsupported model format: {model_path}")
            
        # Load label binarizer
        label_binarizer = pickle.load(open(config.LABEL_TRANSFORM_FILE, 'rb'))
        return model, label_binarizer
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def preprocess_image(image_path, target_size=None):
    """
    Load and preprocess an image for prediction
    """
    if target_size is None:
        target_size = config.DEFAULT_IMAGE_SIZE
        
    try:
        # Load and preprocess the user input image
        user_image = cv2.imread(image_path)
        if user_image is None:
            raise Exception(f"Could not read image from {image_path}")
            
        user_image = cv2.resize(user_image, target_size)
        user_image = user_image.astype(np.float16) / 255.0
        user_image_processed = np.expand_dims(user_image, axis=0)
        
        # Also load the image for display
        user_image_bgr = cv2.imread(image_path)
        user_image_rgb = cv2.cvtColor(user_image_bgr, cv2.COLOR_BGR2RGB)
        
        return user_image_processed, user_image_rgb, user_image
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None, None, None

def predict_disease(model, label_binarizer, preprocessed_image):
    """
    Predict the disease from the preprocessed image
    """
    try:
        predictions = model.predict(preprocessed_image)
        predicted_class = label_binarizer.classes_[np.argmax(predictions)]
        return predicted_class, predictions
    except Exception as e:
        print(f"Error making prediction: {e}")
        return None, None

def save_prediction_result(predicted_class, output_file_path=None):
    """
    Save the prediction result to a file
    """
    if output_file_path is None:
        output_file_path = config.PREDICTION_OUTPUT_FILE
        
    try:
        with open(output_file_path, 'w') as file:
            file.write(f"Predicted Disease: {predicted_class}")
        return True
    except Exception as e:
        print(f"Error saving prediction result: {e}")
        return False

def predict_and_explain(image_path, model_path=None):
    """
    Main function to predict disease and generate explanation
    """
    # Create timestamp for file naming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Load model
    model, label_binarizer = load_model(model_path)
    if model is None or label_binarizer is None:
        return False, "Failed to load model"
    
    # Preprocess image
    preprocessed_image, display_image, original_image = preprocess_image(image_path)
    if preprocessed_image is None:
        return False, "Failed to preprocess image"
    
    # Save input image
    save_input_image(display_image, timestamp)
    
    # Make prediction
    predicted_class, predictions = predict_disease(model, label_binarizer, preprocessed_image)
    if predicted_class is None:
        return False, "Failed to make prediction"
    
    # Save prediction result
    save_prediction_result(predicted_class)
    
    # Generate LIME explanation
    explanation = explain_prediction(model, original_image, timestamp)
    if explanation is None:
        print("Warning: Failed to generate LIME explanation")
    
    print(f"Predicted Disease name: {predicted_class}")
    print(f"All result images have been saved to the '{config.OUTPUT_IMAGES_DIR}' folder with timestamp: {timestamp}")
    
    return True, predicted_class

# Example usage
if __name__ == "__main__":
    image_path = input("Enter the image file path: ")
    success, result = predict_and_explain(image_path)
    if not success:
        print(f"Error: {result}")