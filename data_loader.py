import numpy as np
import cv2
import pickle
from os import listdir
from concurrent.futures import ThreadPoolExecutor
from tensorflow.keras.utils import img_to_array
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config

def convert_image_to_array(image_dir):
    """
    Convert a single image to a numpy array
    """
    try:
        image = cv2.imread(image_dir)
        if image is not None:
            image = cv2.resize(image, config.DEFAULT_IMAGE_SIZE)
            return img_to_array(image)
        else:
            return np.array([])
    except Exception as e:
        print(f"Error: {e}")
        return None

def process_image(image_path):
    """
    Process a single image for the ThreadPoolExecutor
    """
    try:
        image = cv2.imread(image_path)
        if image is not None:
            image = cv2.resize(image, config.DEFAULT_IMAGE_SIZE)
            return img_to_array(image)
        else:
            return None
    except Exception as e:
        print(f"Error: {e}")
        return None

def load_dataset():
    """
    Load and preprocess the dataset using parallel processing
    """
    image_list, label_list = [], []
    
    try:
        print("[INFO] Loading images ...")
        root_dir = listdir(config.DIRECTORY_ROOT)

        for directory in root_dir:
            # remove .DS_Store from list
            if directory == ".DS_Store":
                root_dir.remove(directory)

        with ThreadPoolExecutor() as executor:
            for plant_folder in root_dir:
                plant_disease_image_list = listdir(f"{config.DIRECTORY_ROOT}/{plant_folder}")
                print("checking: ", config.DIRECTORY_ROOT, ",", plant_folder,)

                # remove .DS_Store from list
                if ".DS_Store" in plant_disease_image_list:
                    plant_disease_image_list.remove(".DS_Store")

                print(f"[INFO] Processing {plant_folder} ...")
                image_paths = [f"{config.DIRECTORY_ROOT}/{plant_folder}/{image}" for image in plant_disease_image_list[:config.MAX_IMAGES_PER_CLASS]]
                results = list(executor.map(process_image, image_paths))

                for result in results:
                    if result is not None:
                        image_list.append(result)
                        label_list.append(plant_folder)

        # Count images per class
        class_counts = {}
        for label in label_list:
            if label in class_counts:
                class_counts[label] += 1
            else:
                class_counts[label] = 1
        
        print("[INFO] Image loading completed")
        print("[INFO] Images loaded per class:")
        for class_name, count in class_counts.items():
            print(f"  - {class_name}: {count} images")
            
        return image_list, label_list
    except Exception as e:
        print(f"Error: {e}")
        return [], []

def prepare_data(image_list, label_list):
    """
    Prepare data for training by converting to numpy arrays and splitting into train/test sets
    """
    # Convert labels to one-hot encoding
    label_binarizer = LabelBinarizer()
    image_labels = label_binarizer.fit_transform(label_list)
    pickle.dump(label_binarizer, open(config.LABEL_TRANSFORM_FILE, 'wb'))
    n_classes = len(label_binarizer.classes_)
    
    # Convert image list to numpy array and normalize
    np_image_list = np.array(image_list, dtype=np.float16) / 225.0
    
    # Print dataset statistics
    total_images = len(np_image_list)
    print(f"[INFO] Total number of images loaded: {total_images}")
    
    # Split into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(np_image_list, image_labels, test_size=0.2, random_state=42)
    
    train_images = len(x_train)
    test_images = len(x_test)
    print(f"[INFO] Number of images selected for training: {train_images} ({train_images/total_images*100:.2f}%)")
    print(f"[INFO] Number of images selected for testing: {test_images} ({test_images/total_images*100:.2f}%)")
    
    return x_train, x_test, y_train, y_test, n_classes

def get_data_augmentation():
    """
    Create data augmentation generator
    """
    return ImageDataGenerator(
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

def load_and_prepare_data():
    """
    Complete data loading and preparation pipeline
    """
    image_list, label_list = load_dataset()
    if not image_list or not label_list:
        return None, None, None, None, None, None
    
    x_train, x_test, y_train, y_test, n_classes = prepare_data(image_list, label_list)
    aug = get_data_augmentation()
    
    return x_train, x_test, y_train, y_test, n_classes, aug