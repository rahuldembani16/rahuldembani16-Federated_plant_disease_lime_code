import os
import pickle
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

import config
from data_loader import load_and_prepare_data
from model import build_model

def train_model():
    """
    Train the plant disease detection model
    """
    # Set random seeds for reproducibility
    tf.compat.v1.set_random_seed(0)
    np.random.seed(0)
    
    # Load and prepare data
    print("[INFO] Loading and preparing data...")
    x_train, x_test, y_train, y_test, n_classes, aug = load_and_prepare_data()
    if x_train is None:
        print("[ERROR] Failed to load and prepare data")
        return False
    
    # Build model
    print("[INFO] Building model...")
    model = build_model(n_classes)
    
    # Setup callbacks
    print("[INFO] Setting up callbacks...")
    # ModelCheckpoint to save the best model
    checkpoint = ModelCheckpoint(
        filepath=os.path.join(config.CNN_MODEL_PATH, config.BEST_MODEL_FILE),
        monitor='val_accuracy',  # Monitor validation accuracy
        save_best_only=True,     # Only save when val_accuracy improves
        mode='max',              # We want to maximize accuracy
        verbose=1                # Print message when model is saved
    )
    
    # EarlyStopping to prevent overfitting
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,               # Number of epochs with no improvement
        restore_best_weights=True, # Restore model weights from the epoch with the best value
        verbose=1
    )
    
    # ReduceLROnPlateau to reduce learning rate when metrics plateau
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,              # Factor by which to reduce learning rate
        patience=5,              # Number of epochs with no improvement
        min_lr=1e-6,            # Minimum learning rate
        verbose=1
    )
    
    # Combine all callbacks
    callbacks = [checkpoint, early_stopping, reduce_lr]
    
    # Train model
    print("[INFO] Training model...")
    history = model.fit(
        aug.flow(x_train, y_train, batch_size=config.BATCH_SIZE),
        validation_data=(x_test, y_test),
        steps_per_epoch=len(x_train) // config.BATCH_SIZE,
        epochs=config.EPOCHS, 
        verbose=1,
        callbacks=callbacks
    )
    
    # Print final metrics
    final_training_accuracy = history.history['accuracy'][-1]
    final_validation_accuracy = history.history['val_accuracy'][-1]
    final_training_loss = history.history['loss'][-1]
    final_validation_loss = history.history['val_loss'][-1]
    
    print(f"Final Training Accuracy: {final_training_accuracy * 100:.2f}%")
    print(f"Final Validation Accuracy: {final_validation_accuracy * 100:.2f}%")
    print(f"Final Training Loss: {final_training_loss:.4f}")
    print(f"Final Validation Loss: {final_validation_loss:.4f}")
    
    # Save training visualizations
    save_training_visualizations(history)
    
    # Load the best model for final evaluation
    print("[INFO] Loading the best model...")
    best_model_path = os.path.join(config.CNN_MODEL_PATH, config.BEST_MODEL_FILE)
    if os.path.exists(best_model_path):
        best_model = tf.keras.models.load_model(best_model_path)
        
        # Evaluate with the best model
        print("[INFO] Evaluating the best model...")
        final_test_loss, final_test_accuracy = best_model.evaluate(x_test, y_test, verbose=1)
        print(f"Best Model Test Accuracy: {final_test_accuracy * 100:.2f}%")
        
        # Save the best model in pickle format for compatibility with existing code
        save_model(best_model)
    else:
        print("[WARNING] Best model file not found. Saving the final model instead.")
        save_model(model)
    
    return True

def save_training_visualizations(history):
    """
    Save training and validation accuracy/loss plots
    """
    # Create images directory if it doesn't exist
    os.makedirs(config.OUTPUT_IMAGES_DIR, exist_ok=True)
    
    # Generate timestamp for file naming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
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
    plt.savefig(f'{config.OUTPUT_IMAGES_DIR}/training_validation_accuracy_{timestamp}.png')
    plt.close()
    
    # Training and validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, loss, 'b', label='Training loss')
    plt.plot(epochs_range, val_loss, 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(f'{config.OUTPUT_IMAGES_DIR}/training_validation_loss_{timestamp}.png')
    plt.close()
    
    print(f"[INFO] Training visualizations saved to {config.OUTPUT_IMAGES_DIR}")

def save_model(model):
    """
    Save the trained model to disk
    """
    # Create model directory if it doesn't exist
    os.makedirs(config.CNN_MODEL_PATH, exist_ok=True)
    
    # Save model
    model_file_path = os.path.join(config.CNN_MODEL_PATH, config.MODEL_FILE)
    print(f"[INFO] Saving model to {model_file_path}...")
    pickle.dump(model, open(model_file_path, 'wb'))
    print("[INFO] Model saved successfully")

if __name__ == "__main__":
    train_model()