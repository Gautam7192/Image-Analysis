import tensorflow as tf
import os

# Define paths for training and validation datasets (images & labels)
train_img_dir = "AI-TOD/aitodtoolkit/xview/xview_aitod_sets/train/images"
train_label_dir = "AI-TOD/aitodtoolkit/xview/xview_aitod_sets/train/labels"

val_img_dir = "AI-TOD/aitodtoolkit/xview/xview_aitod_sets/val/images"
val_label_dir = "AI-TOD/aitodtoolkit/xview/xview_aitod_sets/val/labels"

# Define constants for image processing
IMG_SIZE = (512, 512)  # Resize images to 512x512
BATCH_SIZE = 16  # Batch size for dataset loading
MAX_BBOX = 100  # Maximum bounding boxes per image to ensure fixed-size labels

# Function to load and preprocess images
def load_image(img_path):
    img = tf.io.read_file(img_path)  # Read image file as binary data
    img = tf.image.decode_png(img, channels=3)  # Decode PNG image into tensor
    img = tf.image.resize(img, IMG_SIZE)  # Resize image to the specified dimensions
    img = img / 255.0  # Normalize pixel values to [0,1] range
    return img

# Function to load and parse labels (bounding boxes)
def load_label(label_path):
    label = tf.io.read_file(label_path)  # Read label file
    label = tf.strings.strip(label)  # Remove extra spaces or newlines
    label = tf.strings.split(label, sep="\n")  # Split lines into individual bounding box entries

    # Helper function to parse a single line (bounding box coordinates)
    def parse_line(line):
        parts = tf.strings.split(line, sep=" ")  # Split line by spaces
        bbox = tf.strings.to_number(parts[:4], out_type=tf.float32)  # Convert first 4 values to floats (x, y, width, height)
        return bbox

    labels = tf.map_fn(parse_line, label, dtype=tf.float32)  # Apply parsing function to all label lines

    # Pad labels to fixed MAX_BBOX size (to maintain uniform tensor shape)
    pad_size = MAX_BBOX - tf.shape(labels)[0]  # Calculate required padding
    labels = tf.cond(
        tf.shape(labels)[0] < MAX_BBOX,
        lambda: tf.pad(labels, [[0, pad_size], [0, 0]], constant_values=-1),  # Pad if fewer than MAX_BBOX
        lambda: labels[:MAX_BBOX]  # Truncate if more than MAX_BBOX
    )

    return labels

# Function to create dataset (pairs images with corresponding labels)
def create_dataset(img_dir, label_dir, batch_size=32):
    img_files = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(".png")])  # Get sorted list of image file paths
    label_files = sorted([os.path.join(label_dir, f.replace(".png", ".txt")) for f in os.listdir(img_dir) if f.endswith(".png")])  # Get corresponding label file paths

    img_ds = tf.data.Dataset.from_tensor_slices(img_files).map(load_image, num_parallel_calls=tf.data.AUTOTUNE)  # Create dataset of images
    label_ds = tf.data.Dataset.from_tensor_slices(label_files).map(load_label, num_parallel_calls=tf.data.AUTOTUNE)  # Create dataset of labels

    dataset = tf.data.Dataset.zip((img_ds, label_ds))  # Combine images and labels into a single dataset
    dataset = dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)  # Shuffle, batch, and prefetch data for efficiency

    return dataset

# Create train and validation datasets
train_dataset = create_dataset(train_img_dir, train_label_dir, BATCH_SIZE)
val_dataset = create_dataset(val_img_dir, val_label_dir, BATCH_SIZE)

# Test dataset loading by fetching one batch
for images, labels in train_dataset.take(1):
    print("Loaded a batch of images:", images.shape)  # Expected shape: (batch_size, 512, 512, 3)
    print("Loaded a batch of labels:", labels.shape)  # Expected shape: (batch_size, MAX_BBOX, 4)

# Define a simple CNN model for object detection
def create_cnn():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(512, 512, 3)),  # First convolutional layer
        tf.keras.layers.MaxPooling2D(2,2),  # Downsampling to reduce spatial dimensions

        tf.keras.layers.Conv2D(64, (3,3), activation='relu'),  # Second convolutional layer
        tf.keras.layers.MaxPooling2D(2,2),  # Further downsampling

        tf.keras.layers.Conv2D(128, (3,3), activation='relu'),  # Third convolutional layer
        tf.keras.layers.MaxPooling2D(2,2),  # Reduce dimensions further

        tf.keras.layers.Flatten(),  # Flatten output before fully connected layers
        tf.keras.layers.Dense(128, activation='relu'),  # Fully connected layer
        tf.keras.layers.Dense(MAX_BBOX * 4),  # Output layer predicting bounding box coordinates
        tf.keras.layers.Reshape((MAX_BBOX, 4))  # Reshape output to match padded label format
    ])
    return model

# Create CNN model
model = create_cnn()

# Compile model (loss function & optimizer)
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])  # Initial compilation (incorrect loss)
model.compile(optimizer='adam', loss='mse', metrics=['mae'])  # Corrected loss function for regression task

# Train the model using the dataset
model.fit(train_dataset, validation_data=val_dataset, epochs=10)  # Train for 10 epochs

# Save trained model to disk
model.save("cnn_model.h5")  # Save model for later use

print("🎯 Training complete & model saved!")  # Indicate successful training completion
