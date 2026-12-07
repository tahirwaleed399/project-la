from image_tools import load_image, add_noise, calculate_mse
from svd import manual_svd, reconstruct_image
from output_tools import save_report, save_comparison


# Change these settings to try a different experiment.
image_name = "smooth_landscape.png"
noise_level = 25
seed = 42
ranks = [5, 50]
show_plot = True


# 1. Read the image as a 256 x 256 grayscale matrix.
print("1. Loading the image")
original = load_image(image_name)

# 2. Add noise. The same seed gives the same random noise.
print("2. Adding Gaussian noise")
noisy = add_noise(original, noise_level, seed)
noisy_error = calculate_mse(original, noisy)

# 3. Calculate our SVD once, then reuse it for every rank.
print("3. Calculating SVD")
U, singular_values, Vt = manual_svd(noisy)

# Include full rank so we can compare it with the smaller ranks.
full_rank = original.shape[0]
ranks.append(full_rank)

# These lists store the images, their titles, and their errors.
images = [original, noisy]
titles = ["Original", "Noisy"]
errors = [0.0, noisy_error]

# 4. Rebuild the image with each rank and compare it with the original.
print("4. Reconstructing images and calculating MSE")
print("Noisy MSE: " + str(round(noisy_error, 6)))

for rank in ranks:
    reconstructed = reconstruct_image(U, singular_values, Vt, rank)
    error = calculate_mse(original, reconstructed)

    images.append(reconstructed)
    titles.append("Rank " + str(rank))
    errors.append(error)

    print("Rank " + str(rank) + " MSE: " + str(round(error, 6)))

# 5. Save the numbers and the image comparison in results/.
print("5. Saving results")
report_file = save_report(image_name, noise_level, seed, ranks, errors)
plot_file = save_comparison(image_name, noise_level, seed, images, titles,
                            errors, show_plot)

print("Report: " + report_file)
print("Plot: " + plot_file)
