# Configuration settings for Plant Disease Detection project

# Paths
DIRECTORY_ROOT = './dataset/plantvillage'
CNN_MODEL_PATH = './model'
OUTPUT_IMAGES_DIR = './images'
PREDICTION_OUTPUT_FILE = 'predicted_disease.txt'
LABEL_TRANSFORM_FILE = 'label_transform.pkl'
MODEL_FILE = 'cnn_model.pkl'
BEST_MODEL_FILE = 'best_model.h5'

# Model parameters
EPOCHS = 100
LEARNING_RATE = 1e-3
BATCH_SIZE = 32

# Data parameters
MAX_IMAGES_PER_CLASS = 300  # Maximum number of images to use from each class

# Image parameters
DEFAULT_IMAGE_SIZE = (256, 256)
WIDTH = 256
HEIGHT = 256
DEPTH = 3

# LIME parameters
LIME_NUM_SAMPLES = 1000
LIME_TOP_LABELS = 5
LIME_HIDE_COLOR = 0
LIME_POSITIVE_FEATURES = 5
LIME_ALL_FEATURES = 10