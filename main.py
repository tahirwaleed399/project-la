import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# basic variabla 
image_name = "smooth_landscape.png"
noise_levels = [10, 25, 50]
seed = 42
ranks = [5, 20, 50]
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


# psnr in dB, more is better
def calculate_psnr(mse):
    return float(10 * np.log10(255 ** 2 / mse))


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
def save_report(image_name, seed, table):
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    report_path = os.path.join(results_folder, name + ".txt")

    with open(report_path, "w", encoding="utf-8") as report:
        report.write("Image: " + image_name + "\n")
        report.write("Size: 256 x 256\n")
        report.write("Seed: " + str(seed) + "\n")
        report.write("PSNR = 10 * log10(255^2 / MSE), both compared with the clean image\n\n")
        report.write("Noise\tImage\t\tMSE\t\tPSNR (dB)\tBetter than noisy?\n")

        for noise_level, title, mse, psnr, better in table:
            line = str(noise_level) + "\t" + title.ljust(8) + "\t" + format(mse, ".2f")
            line = line + "\t\t" + format(psnr, ".2f") + "\t\t" + better
            report.write(line + "\n")

    return report_path


# show all imges side by side, one row for each noise level
def save_comparison(image_name, noise_levels, image_rows, title_rows, show_plot):
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    plot_path = os.path.join(results_folder, name + ".png")

    row_count = len(image_rows)
    column_count = len(image_rows[0])
    plt.figure(figsize=(2.8 * column_count, 3.4 * row_count))

    for row in range(row_count):
        for column in range(column_count):
            plt.subplot(row_count, column_count, row * column_count + column + 1)
            plt.imshow(image_rows[row][column], cmap="gray", vmin=0, vmax=255)
            plt.title(title_rows[row][column])
            plt.axis("off")

    plt.suptitle(image_name + " | noise levels = " + str(noise_levels))
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)

    if show_plot:
        plt.show()

    plt.close()
    return plot_path


# graph of psnr vs rank
def save_psnr_plot(image_name, noise_levels, ranks, psnr_rows, noisy_psnrs, show_plot):
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    plot_path = os.path.join(results_folder, name + "_psnr.png")

    plt.figure(figsize=(8, 5))

    for i in range(len(noise_levels)):
        line = plt.plot(ranks, psnr_rows[i], marker="o",
                        label="noise " + str(noise_levels[i]))
        # dotted line is the noisy image, above it means we improved
        plt.axhline(noisy_psnrs[i], color=line[0].get_color(), linestyle=":")

    plt.xlabel("Rank (k)")
    plt.ylabel("PSNR (dB)")
    plt.title(image_name + " | dotted = noisy image")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)

    if show_plot:
        plt.show()

    plt.close()
    return plot_path


# main part starts here
print("Loading the image...")
original = load_image(image_name)

# also check full rank
full_rank = original.shape[0]
ranks.append(full_rank)

# lists to store evrything
table = []
image_rows = []
title_rows = []
psnr_rows = []
noisy_psnrs = []

# same steps for every noise level
for noise_level in noise_levels:
    print("\nNoise level " + str(noise_level))
    noisy = add_noise(original, noise_level, seed)
    noisy_error = calculate_mse(original, noisy)
    noisy_psnr = calculate_psnr(noisy_error)
    print("Noisy    MSE: " + format(noisy_error, ".2f") + "  PSNR: " + format(noisy_psnr, ".2f"))

    # svd of the noisy one, only once becuase its slow
    U, singular_values, Vt = manual_svd(noisy)

    images = [original, noisy]
    titles = ["Original", "Noise " + str(noise_level) + "\nPSNR: " + format(noisy_psnr, ".2f")]
    psnrs = []
    table.append([noise_level, "Noisy", noisy_error, noisy_psnr, "-"])

    # try every rank one by one
    for rank in ranks:
        reconstructed = reconstruct_image(U, singular_values, Vt, rank)
        error = calculate_mse(original, reconstructed)
        psnr = calculate_psnr(error)

        # small gap so rounding dont count as improvment
        better = "Yes" if error < noisy_error - 0.001 else "No"

        images.append(reconstructed)
        titles.append("Rank " + str(rank) + "\nPSNR: " + format(psnr, ".2f"))
        psnrs.append(psnr)
        table.append([noise_level, "Rank " + str(rank), error, psnr, better])

        print("Rank " + str(rank).ljust(3) + " MSE: " + format(error, ".2f")
              + "  PSNR: " + format(psnr, ".2f"))

    image_rows.append(images)
    title_rows.append(titles)
    psnr_rows.append(psnrs)
    noisy_psnrs.append(noisy_psnr)

print("\nSaving the results...")
# save the resluts
report_file = save_report(image_name, seed, table)
plot_file = save_comparison(image_name, noise_levels, image_rows, title_rows, show_plot)
psnr_file = save_psnr_plot(image_name, noise_levels, ranks, psnr_rows, noisy_psnrs, show_plot)

print("Report: " + report_file)
print("Plot: " + plot_file)
print("PSNR plot: " + psnr_file)
