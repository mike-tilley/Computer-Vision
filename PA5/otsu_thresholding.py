
"""
Michael Tilley
PA5
CAP 5415
11/28/2019

Your tasks:
• First implement a simple thresholding based image binarization algorithm. Plot the histogram for three
different input image. Now based on the plot, perform binarization at three different threshold levels.

• Implement a Otsu thresholding. Use the determined threshold to perform segmentation on the three input
image.

NOTE: You are free to choose any 3 images. If the images are colored, you can convert them to greyscale by
averaging the RGB values at each pixel. You can also use any library function to convert it to greyscale.
"""

# images retrieved from berkley segmentation data set
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt


def view_histogram(image_array, image_name):
    flattened_image = image_array.ravel()
    hist, bin_edges = np.histogram(flattened_image, bins=256, range=(0, 256))
    plt.plot(bin_edges[:-1], hist)
    plt.title(f'{image_name} Histogram')
    plt.xlabel('Intensity')
    plt.ylabel('Frequency')
    plt.xlim([0, 255])
    graph_file= Path(__file__).parent / 'output' / f'{image_name}_histogram.jpg'
    plt.savefig(graph_file)
    plt.clf()

def binarization_thresholding(image_label, image_array, threshold=None, method="binarization"):
    if threshold is None:
        if image_label == 'canyon':
            threshold = 115
        elif image_label == 'building':
            threshold = 120
        else:
            threshold = 180

    binary_image = np.where(image_array > threshold, 1, 0)
    plt.imshow(binary_image, cmap='gray')
    plt.title(f"{method} Threshold on {image_label} Image")
    graph_file = Path(__file__).parent / 'output' / f'{image_label}_{method}_t{threshold}.jpg'
    plt.savefig(graph_file)
    plt.clf()


def otsu_thresholding(image_array):
    #  compute between class variance and maximize it
    # P1, P2 are class probabilities, u_i is mean of object, u = threshold
    # between_class_variance = P1(u1 - u)**2 + P2((u2 - u)**2 = P1P2(u1 - u2)**2
    flattened_image = image_array.ravel()
    hist, bin_edges = np.histogram(flattened_image, bins=256, range=(0, 256))
    total_p = sum(hist)
    between_class_variance = 0
    threshold = 0
    for u in range(0, 256):
        p1 = np.sum(hist[u:]) / total_p
        p2 = np.sum(hist[:u]) / total_p
        u1 = np.mean(hist[u:])
        u2 = np.mean(hist[:u])
        current = p1 * p2 * ((u1 - u2) ** 2)
        if current > between_class_variance:
            between_class_variance = current
            threshold = u
        # print(f"variance at pixel {u} is {current}")
    print(f"between_class_variance {between_class_variance} is maximized by u: {threshold}")
    return threshold


def main():
    visualize_histograms = False
    images = {
        'canyon': 'canyon.jpg',
        'building': 'building.jpg',
        'palm_tree': 'palm_tree.jpg'
    }

    for image_label, image_file in images.items():
        image_path = Path(__file__).parent / 'images' / image_file
        image = Image.open(image_path).convert("L")
        image_array = np.array(image)
        if visualize_histograms:
            view_histogram(image_array=image_array, image_name=image_label)
        binarization_thresholding(image_label=image_label, image_array=image_array)
        threshold = otsu_thresholding(image_array=image_array)
        binarization_thresholding(image_label=image_label,
                                  image_array=image_array,
                                  threshold=threshold,
                                  method="otsu"
                                  )


if __name__ == '__main__':
    main()