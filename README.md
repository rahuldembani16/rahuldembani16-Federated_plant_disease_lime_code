# Plant Disease Detection with Explainable AI

This project implements a Convolutional Neural Network (CNN) for plant disease detection with explainable AI using LIME (Local Interpretable Model-agnostic Explanations).

## Project Structure

The project has been modularized into the following components:

- `config.py`: Configuration settings and constants
- `data_loader.py`: Data loading and preprocessing functions
- `model.py`: CNN model architecture definition
- `train.py`: Model training and evaluation
- `visualization.py`: Visualization utilities
- `explainer.py`: LIME explanation functionality
- `predict_and_explain.py`: Disease prediction and explanation generation
- `main.py`: Main entry point for the application

## Setup and Installation

1. Clone the repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Prepare your dataset in the following structure:

```
dataset/
└── plantvillage/
    ├── disease_class_1/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    ├── disease_class_2/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    └── ...
```

## Usage

### Training the Model

To train the model on your dataset:

```bash
python train.py
```

This will:
1. Load and preprocess the dataset
2. Build and train the CNN model
3. Save the trained model to the `model` directory
4. Generate training/validation plots in the `images` directory

### Making Predictions

To predict diseases from plant images and generate explanations:

```bash
python main.py [image_path]
```

If no image path is provided, you will be prompted to enter one.

This will:
1. Load the trained model
2. Preprocess the input image
3. Predict the plant disease
4. Generate LIME explanations
5. Save the results to the `images` directory

## Explainable AI with LIME

This project uses LIME to explain the predictions made by the CNN model. LIME works by perturbing the input image and observing how the model's predictions change, allowing it to identify which parts of the image are most important for the prediction.

The LIME explanations are saved as images in the `images` directory, showing:
- Positive features (regions that contribute positively to the prediction)
- All features (both positive and negative contributions)

## Files Description

- `config.py`: Contains all configuration variables and constants
- `data_loader.py`: Handles data loading and preprocessing operations
- `model.py`: Defines the CNN model architecture
- `train.py`: Handles model training and evaluation
- `visualization.py`: Generates and saves visualizations
- `explainer.py`: Implements explainable AI functionality with LIME
- `predict_and_explain.py`: Handles prediction on new images and explanation generation
- `main.py`: Orchestrates the entire workflow

## Requirements

See `requirements.txt` for the complete list of dependencies.