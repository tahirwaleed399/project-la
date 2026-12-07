import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# basic variabla 
image_name = "smooth_landscape.png"
noise_level = 25
seed = 42
ranks = [5, 50]
show_plot = True


# folder paths
project_folder = os.path.dirname(os.path.abspath(__file__))
results_folder = os.path.join(project_folder, "results")


# load the imge in grayscale
def load_image(image_name):
    image_path = os.path.join(project_folder, "images", image_name)
    image = Image.open(image_path)
    image = image.convert("L")
    image = image.resize((256, 256))

    return np.array(image, dtype=float)


# adding randm noise
def add_noise(original, noise_level, seed):
    np.random.seed(seed)
    noise = np.random.normal(0, noise_level, original.shape)

    return np.clip(original + noise, 0, 255)


# calclate the error, less is better
def calculate_mse(original, reconstructed):
    difference = original - reconstructed
    return float(np.mean(difference * difference))


# our own svd funtion
def manual_svd(matrix):
    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError("This SVD function expects a square image matrix.")

    # A transpose A
    gram_matrix = np.dot(matrix.T, matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)

    # sorting eigen values
    positions = np.argsort(eigenvalues)

    U = np.zeros((rows, columns))
    V = np.zeros((columns, columns))
    singular_values = np.zeros(columns)
    scaled_vectors = np.zeros((rows, columns))

    # bigest ones first
    for column in range(columns):
        position = positions[columns - 1 - column]
        right_vector = eigenvectors[:, position]
        V[:, column] = right_vector

        scaled_vector = np.dot(matrix, right_vector)
        scaled_vectors[:, column] = scaled_vector
        singular_values[column] = np.sqrt(np.dot(scaled_vector, scaled_vector))

    # very small values are basicaly zero
    tolerance = singular_values[0] * 1e-12

    for column in range(columns):
        value = singular_values[column]

        if value > tolerance:
            U[:, column] = scaled_vectors[:, column] / value
        else:
            singular_values[column] = 0.0
            U[:, column] = find_remaining_vector(U, column)

    return U, singular_values, V.T


# gram schmidt for the zero case
def find_remaining_vector(U, used_columns):
    rows = U.shape[0]

    for row in range(rows):
        vector = np.zeros(rows)
        vector[row] = 1.0

        for repeat in range(2):
            for column in range(used_columns):
                existing_vector = U[:, column]
                amount = np.dot(existing_vector, vector)
                vector = vector - amount * existing_vector

        length = np.sqrt(np.dot(vector, vector))

        if length > 1e-10:
            return vector / length

    raise ValueError("Could not find the remaining singular vector.")


# make the image agian using k values
def reconstruct_image(U, singular_values, Vt, rank):
    if rank < 1 or rank > len(singular_values):
        raise ValueError("Rank must be between 1 and the image size.")

    U_small = U[:, :rank]
    Vt_small = Vt[:rank, :]

    # diagnal matrix
    S_small = np.zeros((rank, rank))
    for i in range(rank):
        S_small[i, i] = singular_values[i]

    reconstructed = np.dot(np.dot(U_small, S_small), Vt_small)

    return np.clip(reconstructed, 0, 255)


# save numbers in txt file
def save_report(image_name, noise_level, seed, ranks, errors):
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

        for i in range(len(ranks)):
            line = "Rank " + str(ranks[i]) + " MSE: " + str(round(errors[i + 2], 6))
            report.write(line + "\n")

    return report_path


# show all imges side by side
def save_comparison(image_name, noise_level, seed, images, titles,
                    errors, show_plot):
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    plot_path = os.path.join(results_folder, name + ".png")

    image_count = len(images)
    plt.figure(figsize=(15, 4))

    for i in range(image_count):
        plt.subplot(1, image_count, i + 1)
        plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)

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



# main part starts here
print("Loading the image...")
original = load_image(image_name)

print("Adding some noise...")
noisy = add_noise(original, noise_level, seed)
noisy_error = calculate_mse(original, noisy)

print("Calculating the SVD...")
# svd only once, its slow
U, singular_values, Vt = manual_svd(noisy)

# also check full rank
full_rank = original.shape[0]
ranks.append(full_rank)

# lists to store evrything
images = [original, noisy]
titles = ["Original", "Noisy"]
errors = [0.0, noisy_error]

print("Rebuilding the image at each rank...")
print("Noisy MSE: " + str(round(noisy_error, 6)))

# try every rank one by one
for rank in ranks:
    reconstructed = reconstruct_image(U, singular_values, Vt, rank)
    error = calculate_mse(original, reconstructed)

    images.append(reconstructed)
    titles.append("Rank " + str(rank))
    errors.append(error)

    print("Rank " + str(rank) + " MSE: " + str(round(error, 6)))

print("Saving the results...")
# save the resluts
report_file = save_report(image_name, noise_level, seed, ranks, errors)
plot_file = save_comparison(image_name, noise_level, seed, images, titles,
                            errors, show_plot)

print("Report: " + report_file)
print("Plot: " + plot_file)
