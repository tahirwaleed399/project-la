import os
import numpy as np
from PIL import Image


# Find the project folder so image paths work from any starting folder.
project_folder = os.path.dirname(os.path.abspath(__file__))


def load_image(image_name):
    image_path = os.path.join(project_folder, "images", image_name)

    image = Image.open(image_path)
    image = image.convert("L")  # L means grayscale.
    image = image.resize((256, 256))

    matrix = np.array(image, dtype=float)
    return matrix


def add_noise(original, noise_level, seed):
    np.random.seed(seed)
    noise = np.random.normal(0, noise_level, original.shape)
    noisy = original + noise

    # Image brightness must stay between 0 and 255.
    noisy = np.clip(noisy, 0, 255)
    return noisy


def calculate_mse(original, reconstructed):
    # MSE is the average squared difference between matching pixels.
    difference = original - reconstructed
    squared_difference = difference * difference
    error = np.mean(squared_difference)
    return float(error)
