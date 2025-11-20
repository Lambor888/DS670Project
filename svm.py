import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score, KFold
import joblib

print("Loading MNIST dataset...")
(X_train, y_train), (X_test, y_test) = mnist.load_data()    

#normalize the data
X_train = X_train.astype('float32') / 255.0

#flatten the images 60000, 28, 28 -> 60000, 784
X_train = X_train.reshape((X_train.shape[0], -1))

Y_train = y_train

C_values = [0.01, 0.1, 1, 10, 100]
N_splits = 5

# Create a KFold object
kf = KFold(n_splits=N_splits, shuffle=True, random_state=42)

print(f"Performing {N_splits} cross-validation for different C values...")

resules = {}

# Loop through each C value
for C in C_values:
    # Create a LinearSVC model with the current C value
    svc = LinearSVC(C=C, random_state=42, max_iter=10000)

    # Perform cross-validation
    scores = cross_val_score(svc, X_train, Y_train, cv=kf, scoring='accuracy', n_jobs=-1)

    # Store the results
    resules[C] = (scores, np.mean(scores), np.std(scores))

    # Print the mean and standard deviation of the cross-validation scores
    print(f"C={C}: Mean CV Score = {scores.mean():.4f}, Std Dev = {scores.std():.4f}, Mean Accuracy Scores = {np.mean(scores):.4f}, Std Dev of Accuracy Scores = {np.std(scores):.4f}")
    svc.fit(X_train, Y_train)

    try:
        joblib_filename = f'svm_mnist_C_{C}.joblib'
        joblib.dump(svc, joblib_filename)
    except Exception as e:
        print(f"Error occurred while writing to file: {e}")

print("Cross-validation complete.")
for C, (scores, mean_score, std_score) in resules.items():
    print(f"C={C}: Mean CV Score = {mean_score:.4f}, Std Dev = {std_score:.4f}")

