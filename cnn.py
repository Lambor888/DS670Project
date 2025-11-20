import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Activation, BatchNormalization, Add, GlobalAveragePooling2D
import numpy as np
import time

# Load MNIST dataset
print("Loading MNIST dataset...")
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize the data
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Reshape the data to add a channel dimension (for grayscale images) (28, 28) -> (28, 28, 1)
X_train = X_train.reshape((X_train.shape[0], 28, 28, 1))
X_test = X_test.reshape((X_test.shape[0], 28, 28, 1))

# Convert labels to categorical one-hot encoding
num_classes = 10
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)

print("Data loaded and preprocessed.")

# Define a simple ResNet model
def resnet_block(input_tensor, filters, kernel_size=3, stride=1):
    # A basic ResNet block with two convolutional layers and a skip connection
    x = Conv2D(filters, kernel_size=kernel_size, strides=stride, padding='same')(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = Conv2D(filters, kernel_size=kernel_size, padding='same')(x)
    x = BatchNormalization()(x)

    if stride != 1 or input_tensor.shape[-1] != filters:
        shortcut = Conv2D(filters, kernel_size=1, strides=stride)(input_tensor)
        shortcut = BatchNormalization()(shortcut)
    else:
        shortcut = input_tensor

    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

# Build the ResNet model
def build_resnet(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    # Initial convolutional layer
    x = Conv2D(32, kernel_size=3, strides=1, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2), strides=2)(x) # Downsample 14x14

    # Add ResNet blocks
    x = resnet_block(x, 32) # First block
    x = resnet_block(x, 32) # Second block
    x = resnet_block(x, 64, stride=2) # Downsample 7x7
    x = resnet_block(x, 64) # Fourth block

    # Global average pooling and output layer
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model

# Build and compile the model
input_shape = (28, 28, 1)
resultfile = "record.txt"
LEARNING_RATE = [0.1, 0.01, 0.001]
BATCH_SIZE = 64
EPOCHS = 20

for lr in LEARNING_RATE:
    print(f"\nTraining with learning rate: {lr}")
    model = build_resnet(input_shape, num_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss='categorical_crossentropy',
                metrics=['accuracy'])

    print("Starting training...")
    startTime = time.time()
    # Train the model
    history = model.fit(X_train, y_train,
                        batch_size=BATCH_SIZE,
                        epochs=EPOCHS,
                        validation_split=0.1,
                        verbose=1)

    print("Training complete.")
    endTime = time.time()
    print(f"Total training time: {endTime - startTime:.2f} seconds")
    # Evaluate the model on the test set
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    try:
        new_line = f"Second run,\nLearning Rate: {lr},\nBatch Size: {BATCH_SIZE},\nEpochs: {EPOCHS},\nTraining Time: {endTime - startTime:.2f} seconds,\nTest Loss: {test_loss:.4f},\nTest Accuracy: {test_accuracy:.4f}\n"
        with open(resultfile, "a") as f:
            f.write(new_line)
        model_save_path = "resnet_mnist_model_{}_second_run.keras".format(lr)
        model.save(model_save_path)
    except Exception as e:
        print(f"Error occurred: {e}")
