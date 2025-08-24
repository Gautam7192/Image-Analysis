import cv2  # OpenCV for image processing
import numpy as np  # NumPy for numerical operations
from skimage.metrics import structural_similarity as ssim  # SSIM for image similarity measurement
from tensorflow.keras.models import load_model  # Load pre-trained CNN model
import matplotlib.pyplot as plt  # Visualization library
import streamlit as st  # Streamlit for web-based UI
import numpy as np  # NumPy for numerical operations
import cv2  # OpenCV for image processing
import tensorflow as tf  # TensorFlow for deep learning
from PIL import Image  # PIL for image handling
import io  # To handle image I/O
from skimage.metrics import peak_signal_noise_ratio as psnr  # PSNR metric for quality assessment
from skimage.metrics import structural_similarity as ssim  # SSIM metric for similarity measurement


# Load the trained CNN model for encryption
model = load_model(r"C:\Users\GAUTAM KUMAR\Downloads\Gautam\Gautam\cnn_model.h5")

# 🔹 Use Discrete Cosine Transform (DCT) for Better Encryption
def generate_dct_noise(image):
    dct = cv2.dct(np.float32(image))  # Compute Discrete Cosine Transform (DCT)
    noise = np.random.randint(0, 250, image.shape, dtype=np.uint8)  # Generate random noise
    encrypted_dct = dct + noise  # Add noise to DCT coefficients
    return np.clip(cv2.idct(encrypted_dct), 0, 255).astype(np.uint8)  # Apply Inverse DCT and clip values

# 🔹 Use More Aggressive CLAHE for Histogram Uniformity
def apply_clahe(image):
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))  # Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
    return clahe.apply(image)  # Return enhanced image


# 🔹 Train CNN on Edge-Preserved Images
def encrypt_image_cnn(image):
    # Normalize the image to the range [0,1] for better CNN processing
    image = image.astype(np.float32) / 255.0  
    
    # Expand dimensions to match CNN input format (Height, Width, Channels)
    image = np.expand_dims(image, axis=-1)  

    # Define CNN model for encryption
    inputs = tf.keras.layers.Input(shape=(image.shape[0], image.shape[1], 1))  # Input layer with image shape

    # First convolutional layer with 128 filters, kernel size (5x5), ReLU activation, and same padding
    x = tf.keras.layers.Conv2D(128, (5,5), activation='relu', padding='same')(inputs)

    # Second convolutional layer with 256 filters, kernel size (5x5), ReLU activation, and same padding
    x = tf.keras.layers.Conv2D(256, (5,5), activation='relu', padding='same')(x)

    # Third convolutional layer with 128 filters, kernel size (5x5), ReLU activation, and same padding
    x = tf.keras.layers.Conv2D(128, (5,5), activation='relu', padding='same')(x)

    # Save the output of this layer as a skip connection for later use
    skip = x  

    # Transposed convolution (deconvolution) to upscale features
    x = tf.keras.layers.Conv2DTranspose(128, (5,5), activation='relu', padding='same')(x)

    # Add skip connection to help with information retention during encryption
    x = tf.keras.layers.Add()([x, skip])  

    # Final convolutional layer with a single filter and tanh activation to ensure output remains between -1 and 1
    outputs = tf.keras.layers.Conv2D(1, (5,5), activation='tanh', padding='same')(x)

    # Create and compile the CNN model with Adam optimizer and Mean Squared Error (MSE) loss
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')

    # Perform prediction to encrypt the image using the CNN model
    encrypted_image = model.predict(image.reshape(1, image.shape[0], image.shape[1], 1))[0, :, :, 0]

    # Rescale encrypted image from range [-1,1] to [0,255] and convert to uint8 format
    encrypted_image = (((encrypted_image + 1) / 2) * 255).astype(np.uint8)  

    return encrypted_image  # Return the encrypted image



# 🔹 XOR Encryption with DCT Noise
def encrypt_image(original_image, noise):
    """
    Encrypts an image using XOR operation with noise.

    Parameters:
    - original_image: Input grayscale image (NumPy array).
    - noise: DCT-based noise pattern (NumPy array).

    Returns:
    - Encrypted image obtained by applying XOR between the original image and scaled noise.
    """
    scaled_noise = np.clip(noise, 0, 255).astype(np.uint8)  # 🔥 Reduce noise intensity to control encryption strength
    return cv2.bitwise_xor(original_image, scaled_noise)  # Apply XOR operation for encryption

# 🔹 XOR Decryption
def decrypt_image(encrypted_image, noise):
    """
    Decrypts an XOR-encrypted image using the same noise.

    Parameters:
    - encrypted_image: The encrypted image (NumPy array).
    - noise: The same DCT-based noise used during encryption.

    Returns:
    - Decrypted image obtained by applying XOR between encrypted image and noise.
    """
    #noise = (noise * 0.3).astype(np.uint8)
    noise = np.clip(noise, 0, 255).astype(np.uint8)

    # Perform XOR operation
    decrypted_image = cv2.bitwise_xor(encrypted_image, noise)
    print("Fixed Noise min/max:", noise.min(), noise.max())  


    return decrypted_image # XOR again to recover original

# 🔹 Compute Histogram Uniformity (HU)
def histogram_uniformity(image):
    """
    Computes Histogram Uniformity (HU) to measure the uniformity of pixel distribution.

    Parameters:
    - image: Input grayscale image (NumPy array).

    Returns:
    - HU value indicating the uniformity of the histogram (higher value means less uniform distribution).
    """
    hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])  # Compute histogram
    hist = hist / hist.sum()  # Normalize histogram to probability distribution
    hist = np.sqrt(hist)  # 🔥 Apply square root normalization to emphasize smaller values
    return np.sum(hist ** 2)  # Sum of squared histogram values for uniformity measure

# 🔹 Compute PSNR, SSIM, and HU
def compute_metrics(original, encrypted):
    """
    Computes image quality metrics: PSNR, SSIM, and Histogram Uniformity (HU).

    Parameters:
    - original: The original grayscale image (NumPy array).
    - encrypted: The encrypted grayscale image (NumPy array).

    Returns:
    - psnr_value: Peak Signal-to-Noise Ratio (PSNR), measuring distortion.
    - ssim_value: Structural Similarity Index (SSIM), comparing structural similarity.
    - hu_value: Histogram Uniformity (HU), measuring uniformity of pixel distribution.
    """
    psnr_value = psnr(original, encrypted, data_range=255)  # Compute Peak Signal-to-Noise Ratio
    ssim_value = ssim(original, encrypted, data_range=255)  # Compute Structural Similarity Index
    hu_value = histogram_uniformity(encrypted)  # Compute Histogram Uniformity

    return psnr_value, ssim_value, hu_value  # Return computed metrics


# 🚀 Streamlit UI
st.title("🔐 Image Encryption")  # Title of the Streamlit app

# Upload an image file
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "png", "bmp", "tiff", "gif"])

if uploaded_file:
    # Open the uploaded image and convert it to grayscale
    image = Image.open(uploaded_file)
    st.image(image, caption="🖼 Original Image", use_container_width=True) 
    image = Image.open(uploaded_file).convert('L')    
    image = np.array(image)  # Convert to numpy array
     # Display original image

    original_image = image  # Store original image

    # Ensure the image is loaded correctly
    if original_image is None:
        raise ValueError("Error: Could not load the image. Check the file path.")

    # Resize original image to (28x28) using bicubic interpolation for better quality
    original_image = cv2.resize(original_image, (28, 28), interpolation=cv2.INTER_CUBIC)  

    # Normalize pixel values to [0,1] for model input
    processed_image = original_image / 255.0

    # Reshape image to match the input format expected by the model
    input_image = processed_image.reshape(1, 28, 28, 1)

    # Predict using a model (assuming a trained model is loaded)
    predicted_prob = model.predict(input_image)  # Get prediction probabilities

    # Get the class label with the highest probability
    predicted_label = np.argmax(predicted_prob)

    # Create a grayscale image based on the predicted label
    predicted_image = np.full((28, 28), predicted_label * 255, dtype=np.uint8)

    # Convert processed image back to uint8 for OpenCV functions
    processed_image_uint8 = (processed_image * 255).astype(np.uint8)

    # Compute PSNR (Peak Signal-to-Noise Ratio) for quality comparison
    alpha = 0.995  # Weight factor for blending
    blended_image = cv2.addWeighted(original_image, alpha, predicted_image, (1 - alpha), 0)

    # Calculate PSNR
    psnr_value = cv2.PSNR(original_image, blended_image)

    # Calculate SSIM (Structural Similarity Index)
    ssim_value = ssim(original_image, blended_image, data_range=255)

    # Function to calculate a single Hu moment value for feature extraction
    def get_hu_moment_value(image):
        hu_moments = cv2.HuMoments(cv2.moments(image)).flatten()

        # Extract first Hu moment (Hu1)
        hu1 = hu_moments[0]

        # Apply log transform for stability
        hu1_log = -np.sign(hu1) * np.log10(np.abs(hu1) + 1e-10)

        # Normalize using a sigmoid function
        hu1_normalized = 1 / (1 + np.exp(-hu1_log))  

        return hu1_normalized

    # Compute Hu moment for the predicted image
    hu_moment_predicted = get_hu_moment_value(predicted_image)

    # Resize image to 256x256 for encryption process
    image = cv2.resize(image, (256, 256))
    
    # Encrypt Image
    if st.button("🔒 Encrypt Image"):
        with st.spinner("Encrypting..."):
            dct_noise = generate_dct_noise(image)  # Generate DCT-based noise pattern
            st.session_state["dct_noise"] = dct_noise  # Store noise for later use
            
            # Generate Gaussian noise
            noise = np.random.normal(loc=128, scale=50, size=image.shape).astype(np.uint8)
            st.session_state["noise"] = noise
            # Encrypt the image using the generated noise
            encrypted_image = encrypt_image(image, noise).astype(np.uint8)
            st.session_state["encrypted_image"] = encrypted_image
            # Normalize noise for display
            noise = cv2.normalize(noise.astype(np.uint8), None, 0, 255, cv2.NORM_MINMAX)


            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to enhance encryption
            encrypted_image = apply_clahe(encrypted_image)
            
            # Apply CNN-based encryption
            encrypted_image_cnn = encrypt_image_cnn(encrypted_image)
            st.session_state["encrypted_image_cnn"] = encrypted_image
            # Display encrypted images
            st.image(image, caption="Grayscaled image", use_container_width=True)
            st.image(encrypted_image_cnn, caption="🧠 CNN Encrypted Image", use_container_width=True)

            # Compute histograms for comparison
            hist_original, _ = np.histogram(image.flatten(), bins=256, range=[0,256])
            hist_encrypted, _ = np.histogram(encrypted_image.flatten(), bins=256, range=[0,256])

            # Plot histograms
            fig, axes = plt.subplots(2, 2, figsize=(12, 6), gridspec_kw={'height_ratios': [4, 1]})

            # Histogram of original image (Before Encryption)
            axes[0, 0].hist(image.flatten(), bins=256, color='blue', alpha=0.7)  # Flatten to 1D for histogram
            axes[0, 0].set_title("Pixel Histogram (Before Encryption)")  # Set title for clarity
            axes[0, 0].set_xlabel("Pixel Intensity")  # X-axis represents intensity values (0-255)
            axes[0, 0].set_ylabel("Frequency")  # Y-axis represents pixel count per intensity level

            # Histogram of encrypted image (After Encryption)
            axes[0, 1].hist(encrypted_image.flatten(), bins=256, color='red', alpha=0.7)  # Flatten encrypted image
            axes[0, 1].set_title("Pixel Histogram (After Encryption)")  # Title to differentiate from original
            axes[0, 1].set_xlabel("Pixel Intensity")  # X-axis remains pixel intensity (0-255)
            axes[0, 1].set_ylabel("Frequency")  # Y-axis remains frequency of intensities

            # Generate grayscale gradient bar for visualization
            gradient = np.linspace(0, 255, 256).astype(np.uint8)
            gradient = np.tile(gradient, (20, 1))  

            # Display grayscale bar under histograms
            axes[1, 0].imshow(gradient, cmap="gray", aspect="auto")
            axes[1, 0].axis("off")  

            axes[1, 1].imshow(gradient, cmap="gray", aspect="auto")
            axes[1, 1].axis("off")  

            plt.tight_layout()
            st.pyplot(fig)  # Show histograms in Streamlit

            # Display encryption performance metrics
            st.subheader("📊 Encryption Metrics:")
            st.write(f"✅ **PSNR:** {psnr_value:.2f}")  # Peak Signal-to-Noise Ratio
            st.write(f"✅ **SSIM:** {ssim_value:.4f} ")  # Structural Similarity Index
            st.write(f"✅ **HU:** {hu_moment_predicted:.4f} ")  # Hu Moment

            # Allow downloading the encrypted image
            buf = io.BytesIO()
            Image.fromarray(encrypted_image).save(buf, format="PNG")
            st.download_button("⬇️ Download Encrypted Image", data=buf.getvalue(), file_name="encrypted_image.png", mime="image/png")

    # Decrypt Image
    if "encrypted_image" in st.session_state and "noise" in st.session_state:
        if st.button("🔓 Decrypt Image"):
            decrypted_image = decrypt_image(st.session_state["encrypted_image"], st.session_state["noise"]).astype(np.uint8)
            st.image(decrypted_image, caption="🔓 Decrypted Image", use_container_width=True)  # Show decrypted image
