import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Read Image
def read_file(filename):
    img = cv2.imread(filename)
    if img is None:
        print("Error: Image not found.")
        return None
    # Convert BGR to RGB
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Edge Detection
def edge_mask(img, line_size, blur_value):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.medianBlur(gray, blur_value)

    edges = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        line_size,
        blur_value
    )
    return edges

# Color Quantization using K-Means
def color_quantization(img, k):
    data = np.float32(img).reshape((-1, 3))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, label, center = cv2.kmeans(
        data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    center = np.uint8(center)
    result = center[label.flatten()]
    return result.reshape(img.shape)

# -------- MAIN --------
img = read_file("cele1.jpg")

if img is not None:
    original = img.copy()

    # 1. Edges
    edges = edge_mask(img, line_size=7, blur_value=7)

    # 2. Reduce colors
    quantized = color_quantization(img, k=9)

    # 3. Smooth image
    blurred = cv2.bilateralFilter(quantized, d=9, sigmaColor=200, sigmaSpace=200)

    # 4. Combine edges + colors
    cartoon = cv2.bitwise_and(blurred, blurred, mask=edges)

    # Save output
    if not os.path.exists("images"):
        os.makedirs("images")

    cartoon_bgr = cv2.cvtColor(cartoon, cv2.COLOR_RGB2BGR)
    cv2.imwrite("images/cartoon_image.jpg", cartoon_bgr)

    # Show images
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(cartoon)
    plt.title("Cartoon")
    plt.axis("off")

    plt.show()