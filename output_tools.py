import os
import matplotlib.pyplot as plt


# Save both output files beside the project's images/ folder.
project_folder = os.path.dirname(os.path.abspath(__file__))
results_folder = os.path.join(project_folder, "results")


def save_report(image_name, noise_level, seed, ranks, errors):
    os.makedirs(results_folder, exist_ok=True)
    name = os.path.splitext(image_name)[0]
    report_path = os.path.join(results_folder, name + ".txt")

    # The first two errors belong to the original and noisy images.
    # The remaining errors belong to the ranks, in the same order.
    with open(report_path, "w", encoding="utf-8") as report:
        report.write("Image: " + image_name + "\n")
        report.write("Size: 256 x 256\n")
        report.write("Noise standard deviation: " + str(noise_level) + "\n")
        report.write("Seed: " + str(seed) + "\n")
        report.write("Ranks tested: " + str(ranks) + "\n")
        report.write("Noisy MSE: " + str(round(errors[1], 6)) + "\n")

        for i in range(len(ranks)):
            rank = ranks[i]
            error = errors[i + 2]
            line = "Rank " + str(rank) + " MSE: " + str(round(error, 6))
            report.write(line + "\n")

    return report_path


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
