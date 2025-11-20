import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
from sklearn.svm import LinearSVC
import joblib
import os
import glob
import time
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# --- 1. Define Model File Paths and Parameters ---
CUSTOM_IMAGE_DIR = "test_set"


# SVM Model List (assuming saved with joblib)
SVM_MODELS = {
    'SVM_C_0.1': 'svm_mnist_C_0.1.joblib',
    'SVM_C_0.01': 'svm_mnist_C_0.01.joblib',
    'SVM_C_1': 'svm_mnist_C_1.joblib',
}

# ResNet Model List
RESNET_MODELS = {
    'CNN_LR_0.1': 'resnet_mnist_model_0.1_second_run.keras',
    'CNN_LR_0.01': 'resnet_mnist_model_0.01_second_run.keras',
    'CNN_LR_0.001': 'resnet_mnist_model_0.001_second_run.keras',
}

ALL_LOADED_MODELS = {}

# --- 2. Load All Models ---

print("--- Loading all 6 models ---")

# Load SVM Models
for name, path in SVM_MODELS.items():
    try:
        ALL_LOADED_MODELS[name] = joblib.load(path)
        print(f"Loaded {name} successfully.")
    except Exception as e:
        print(f"Error loading {name} at {path}. (Skipped)")
        # If loading fails, skip the model for testing
        
# Load ResNet Models
for name, path in RESNET_MODELS.items():
    try:
        # Keras models need explicit loading
        ALL_LOADED_MODELS[name] = load_model(path, compile=False) 
        print(f"Loaded {name} successfully.")
    except Exception as e:
        print(f"Error loading {name} at {path}. (Skipped)")
        
# Check if at least one model was loaded
if not ALL_LOADED_MODELS:
    print("FATAL: No models were loaded. Check file paths and existence.")
    exit()


# --- 3. Image Loading and Preprocessing Function ---
def preprocess_image(img_path):
    img = Image.open(img_path).convert('L') # Convert to Grayscale
    if img.size != (28, 28):
        # Resize to 28x28 (assuming LANCZOS resampling is desired)
        img = img.resize((28, 28)) 

    img_array = np.array(img, dtype='float32')
    img_array /= 255.0 # Normalize 0-1

    # --- IMPORTANT: Check your custom image colors ---
    # Invert color (assumed necessary based on previous debugging)
    img_array_inverted = 1.0 - img_array

    # ResNet input (Smooth, Inverted)
    resnet_input = np.expand_dims(img_array_inverted, axis=[0, -1]) 
    
    # SVM Input (Binarized, Inverted)
    # Binary thresholding to eliminate grayscale values
    img_array_binarized = (img_array_inverted > 0.5).astype(np.float32)
    svm_input = img_array_binarized.flatten().reshape(1, -1)


    return resnet_input, svm_input


# --- 4. Execute Testing and Record Results ---
print("\n--- Starting test on custom dataset with all 6 models ---")

image_files = sorted(glob.glob(os.path.join(CUSTOM_IMAGE_DIR, '*.[pj][np]g'))) # Supports png, jpg
results_by_set = {}
num_sets = 0
total_images = len(image_files)
score_card = {name: {'correct': 0, 'total': total_images, 'errors': []} for name in ALL_LOADED_MODELS.keys()}

if not image_files:
    print(f"ERROR: No image files found in directory '{CUSTOM_IMAGE_DIR}'.")
    exit()


for i, img_path in enumerate(image_files):
    filename = os.path.basename(img_path)
    set_index = 'N/A'
    true_label = 'N/A'
    
    try:
        # Filename format: [LABEL]_[SET_INDEX].png
        parts = filename.split('_')
        true_label = int(parts[0])
        set_index = int(parts[1].split('.')[0])
    except:
        print(f"WARNING: Could not extract true label or set index from filename '{filename}'. Skipping scoring/grouping.")


    resnet_input, svm_input = preprocess_image(img_path)
    
    prediction_row = {'file': os.path.basename(img_path), 'true_label': true_label}

    
    for name, model in ALL_LOADED_MODELS.items():
        if 'SVM' in name:
            pred_class = model.predict(svm_input)[0]
        else:
            pred_prob = model.predict(resnet_input, verbose=0)[0]
            pred_class = np.argmax(pred_prob)
            
        prediction_row[name] = pred_class

        # --- Scoring and Error Logging ---
        if true_label != 'N/A':
            if pred_class == true_label:
                score_card[name]['correct'] += 1
            else:
                score_card[name]['errors'].append({
                    'file': filename, 
                    'true': true_label, 
                    'pred': pred_class
                })

    # Group results by set index
    if set_index != 'N/A':
        if set_index not in results_by_set:
            results_by_set[set_index] = []
        results_by_set[set_index].append(prediction_row)

# --- 5. Print Results Summary Table and Accuracy ---
print("\n==========================================================================================================")
print("CUSTOM TEST RESULTS SUMMARY (6 Models Comparison):")
print("==========================================================================================================")

# Dynamic Header Generation
header = f"{'File Name':<15} | {'True Label':<10} | " + " | ".join(f"{name:<15}" for name in ALL_LOADED_MODELS.keys())

# Print results grouped by set number
for set_number in sorted(results_by_set.keys()):
    print(f"\n✨ ** SET {set_number} **")
    print("-" * 55) # Print separator
    print(header)
    print("-" * (15 + 10 + 3 + 15 * len(ALL_LOADED_MODELS) + len(ALL_LOADED_MODELS) * 3))

    # Print prediction results for the current set
    for res in results_by_set[set_number]:
        row = f"{res['file'][:15]:<15} | {res['true_label']:<10} | "
        row += " | ".join(f"{res.get(name, 'N/A'):<15}" for name in ALL_LOADED_MODELS.keys())
        print(row)

print("\n======================================")
print("MODEL ACCURACY SUMMARY:")
print("======================================")

# Print final accuracy
for name, data in score_card.items():
    accuracy = data['correct'] / data['total'] * 100
    print(f"| {name:<10} | Accuracy: {accuracy:.2f}% | Errors: {len(data['errors'])}/{data['total']}")

print("\n======================================")
print("ERROR CLASSIFICATION ANALYSIS:")
print("======================================")

# Print detailed error report
for name, data in score_card.items():
    if data['errors']:
        print(f"\n--- Errors for {name} ({len(data['errors'])} count) ---")
        for error in data['errors']:
            print(f"File: {error['file']} -> True: {error['true']}, Predicted: {error['pred']}")