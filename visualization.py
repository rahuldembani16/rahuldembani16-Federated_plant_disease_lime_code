import os
import matplotlib.pyplot as plt
from datetime import datetime
from skimage.segmentation import mark_boundaries
import config

def save_input_image(image_rgb, timestamp=None, output_dir=None):
    """
    Save the input image to disk
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_dir is None:
        output_dir = config.OUTPUT_IMAGES_DIR
        
    try:
        os.makedirs(output_dir, exist_ok=True)
        plt.figure(figsize=(8, 6))
        plt.imshow(image_rgb)
        plt.title("User Input Image")
        plt.axis('off')
        plt.savefig(f'{output_dir}/user_input_image_{timestamp}.png')
        plt.close()
        return True
    except Exception as e:
        print(f"Error saving input image: {e}")
        return False

def save_training_plots(history, timestamp=None, output_dir=None):
    """
    Save training and validation accuracy/loss plots
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_dir is None:
        output_dir = config.OUTPUT_IMAGES_DIR
        
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract metrics
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']
        epochs_range = range(1, len(acc) + 1)
        
        # Training and validation accuracy
        plt.figure(figsize=(10, 6))
        plt.plot(epochs_range, acc, 'b', label='Training accuracy')
        plt.plot(epochs_range, val_acc, 'r', label='Validation accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.savefig(f'{output_dir}/training_validation_accuracy_{timestamp}.png')
        plt.close()
        
        # Training and validation loss
        plt.figure(figsize=(10, 6))
        plt.plot(epochs_range, loss, 'b', label='Training loss')
        plt.plot(epochs_range, val_loss, 'r', label='Validation loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f'{output_dir}/training_validation_loss_{timestamp}.png')
        plt.close()
        
        return True
    except Exception as e:
        print(f"Error saving training plots: {e}")
        return False

def save_lime_explanations(explanation, timestamp=None, output_dir=None):
    """
    Save LIME explanation visualizations
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if output_dir is None:
        output_dir = config.OUTPUT_IMAGES_DIR
        
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        # Positive features explanation
        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0], 
            positive_only=True, 
            num_features=config.LIME_POSITIVE_FEATURES, 
            hide_rest=False
        )
        plt.figure(figsize=(10, 8))
        plt.imshow(mark_boundaries(temp, mask))
        plt.title("LIME Explanation - Positive Features")
        plt.axis('off')
        plt.savefig(f'{output_dir}/lime_positive_features_{timestamp}.png')
        plt.close()
        
        # All features explanation
        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0], 
            positive_only=False, 
            num_features=config.LIME_ALL_FEATURES, 
            hide_rest=False
        )
        plt.figure(figsize=(10, 8))
        plt.imshow(mark_boundaries(temp, mask))
        plt.title("LIME Explanation - All Features")
        plt.axis('off')
        plt.savefig(f'{output_dir}/lime_all_features_{timestamp}.png')
        plt.close()
        
        return True
    except Exception as e:
        print(f"Error saving LIME explanations: {e}")
        return False