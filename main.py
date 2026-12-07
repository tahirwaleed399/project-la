# Cleaning up a noisy image with SVD.
# We take a grayscale picture, throw some random noise on it, and then see how
# much of the original we can get back by keeping only the biggest singular values.

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# Play around with these to try something different
image_name = "smooth_landscape.png"
noise_level = 25
seed = 42
ranks = [5, 50]
show_plot = True


# Working out where this file lives, so the paths don't break
# when we run it from some other folder
project_folder = os.path.dirname(os.path.abspath(__file__))
results_folder = os.path.join(project_folder, "results")


def load_image(image_name):
    # Opening the picture, making it grayscale ("L") and shrinking it to
    # 256 x 256 so we end up with a nice square matrix to work with
    image_path = os.path.join(project_folder, "images", image_name)
    image = Image.open(image_path)
    image = image.convert("L")
    image = image.resize((256, 256))

    return np.array(image, dtype=float)


def add_noise(original, noise_level, seed):
    # Fixing the seed here so we get the exact same noise on every run,
    # otherwise comparing results would be pointless
    np.random.seed(seed)
    noise = np.random.normal(0, noise_level, original.shape)

    # Pixels can only go from 0 to 255, so we cut off anything outside that
    return np.clip(original + noise, 0, 255)


def calculate_mse(original, reconstructed):
    # Checking how far off we are: take the difference pixel by pixel,
    # square it, and average the whole thing. Smaller is better.
    difference = original - reconstructed
    return float(np.mean(difference * difference))


def manual_svd(matrix):
    # Doing the SVD ourselves with eigenvectors instead of calling np.linalg.svd
    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError("This SVD function expects a square image matrix.")

    # Starting with A transpose times A, its eigenvectors are our V
    gram_matrix = np.dot(matrix.T, matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)

    # argsort goes from smallest to largest, but we want the largest first,
    # so we read this list backwards below
    positions = np.argsort(eigenvalues)

    U = np.zeros((rows, columns))
    V = np.zeros((columns, columns))
    singular_values = np.zeros(columns)
    scaled_vectors = np.zeros((rows, columns))

    for column in range(columns):
        position = positions[columns - 1 - column]
        right_vector = eigenvectors[:, position]
        V[:, column] = right_vector

        # Here we use A * v = sigma * u. So the length of A * v
        # is the singular value we're looking for.
        scaled_vector = np.dot(matrix, right_vector)
        scaled_vectors[:, column] = scaled_vector
        singular_values[column] = np.sqrt(np.dot(scaled_vector, scaled_vector))

    # Anything this tiny is just rounding junk, so we call it zero
    tolerance = singular_values[0] * 1e-12

    for column in range(columns):
        value = singular_values[column]

        if value > tolerance:
            # Dividing by sigma leaves us with the u vector
            U[:, column] = scaled_vectors[:, column] / value
        else:
            # Can't divide by zero, so we make up a vector that fits instead
            singular_values[column] = 0.0
            U[:, column] = find_remaining_vector(U, column)

    return U, singular_values, V.T


def find_remaining_vector(U, used_columns):
    # Only needed when a singular value is zero. We're doing Gram-Schmidt:
    # trying simple unit vectors until one gives us a new direction.
    rows = U.shape[0]

    for row in range(rows):
        vector = np.zeros(rows)
        vector[row] = 1.0

        # Stripping out whatever points along the vectors we already have.
        # Doing it twice because one pass leaves some rounding error behind.
        for repeat in range(2):
            for column in range(used_columns):
                existing_vector = U[:, column]
                amount = np.dot(existing_vector, vector)
                vector = vector - amount * existing_vector

        length = np.sqrt(np.dot(vector, vector))

        # If there's still something left over, we've found our vector
        if length > 1e-10:
            return vector / length

    raise ValueError("Could not find the remaining singular vector.")


def reconstruct_image(U, singular_values, Vt, rank):
    if rank < 1 or rank > len(singular_values):
        raise ValueError("Rank must be between 1 and the image size.")

    # Keeping just the first few columns of U and rows of V transpose
    U_small = U[:, :rank]
    Vt_small = Vt[:rank, :]

    # Putting the singular values we kept along a diagonal
    S_small = np.zeros((rank, rank))
    for i in range(rank):
        S_small[i, i] = singular_values[i]

    # Multiplying the three back together to rebuild the picture
    reconstructed = np.dot(np.dot(U_small, S_small), Vt_small)

    return np.clip(reconstructed, 0, 255)


def save_report(image_name, noise_level, seed, ranks, errors):
    # Writing all the numbers into a text file named after the image
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    report_path = os.path.join(results_folder, name + ".txt")

    with open(report_path, "w", encoding="utf-8") as report:
        report.write("Image: " + image_name + "\n")
        report.write("Size: 256 x 256\n")
        report.write("Noise standard deviation: " + str(noise_level) + "\n")
        report.write("Seed: " + str(seed) + "\n")
        report.write("Ranks tested: " + str(ranks) + "\n")
        report.write("Noisy MSE: " + str(round(errors[1], 6)) + "\n")

        # errors starts with the original and noisy images,
        # that's why we skip ahead by 2 to line it up with the ranks
        for i in range(len(ranks)):
            line = "Rank " + str(ranks[i]) + " MSE: " + str(round(errors[i + 2], 6))
            report.write(line + "\n")

    return report_path


def save_comparison(image_name, noise_level, seed, images, titles,
                    errors, show_plot):
    # Putting all the pictures side by side so we can actually see the difference
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    plot_path = os.path.join(results_folder, name + ".png")

    image_count = len(images)
    plt.figure(figsize=(15, 4))

    for i in range(image_count):
        plt.subplot(1, image_count, i + 1)
        plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)

        # The original has no error to show, everything else does
        title = titles[i]
        if i > 0:
            title = title + "\nMSE: " + str(round(errors[i], 2))

        plt.title(title)
        plt.axis("off")

    heading = image_name + " | noise = " + str(noise_level)
    heading = heading + " | seed = " + str(seed)
    plt.suptitle(heading)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)

    if show_plot:
        plt.show()

    plt.close()
    return plot_path


# This is where the actual experiment runs

print("Loading the image...")
original = load_image(image_name)

print("Adding some noise...")
noisy = add_noise(original, noise_level, seed)
noisy_error = calculate_mse(original, noisy)

# The SVD is the slow part, so we do it once and reuse it for every rank
print("Calculating the SVD...")
U, singular_values, Vt = manual_svd(noisy)

# Throwing in full rank too, to compare it against the smaller ones
full_rank = original.shape[0]
ranks.append(full_rank)

# Collecting each picture with its title and error as we go
images = [original, noisy]
titles = ["Original", "Noisy"]
errors = [0.0, noisy_error]

print("Rebuilding the image at each rank...")
print("Noisy MSE: " + str(round(noisy_error, 6)))

for rank in ranks:
    reconstructed = reconstruct_image(U, singular_values, Vt, rank)
    error = calculate_mse(original, reconstructed)

    images.append(reconstructed)
    titles.append("Rank " + str(rank))
    errors.append(error)

    print("Rank " + str(rank) + " MSE: " + str(round(error, 6)))

print("Saving the results...")
report_file = save_report(image_name, noise_level, seed, ranks, errors)
plot_file = save_comparison(image_name, noise_level, seed, images, titles,
                            errors, show_plot)

print("Report: " + report_file)
print("Plot: " + plot_file)
