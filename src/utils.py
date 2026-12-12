"""

@author: Serena Grazia De Benedictis, Grazia Gargano, Gaetano Settembre
"""

import os
import time
import cv2
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
import tensorly as tl
from tensorly.decomposition import tucker


def _read_label_images(label_path):
    """
    Yield the grayscale images of a class folder in a deterministic (sorted) order,
    skipping files that are not readable images (e.g. .DS_Store).
    """
    for file in tqdm(sorted(os.listdir(label_path))):
        image = cv2.imread(os.path.join(label_path, file), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        yield image


def import_data(dataset_path, labels, image_size):
    x_data = []
    y_data = []

    for label in labels:
        label_path = os.path.join(dataset_path, label)

        for image in _read_label_images(label_path):
            image = cv2.GaussianBlur(image, (5, 5), 0)
            image = cv2.convertScaleAbs(image, alpha=1.5, beta=80)
            image = cv2.resize(image, (image_size, image_size))

            x_data.append(image)
            y_data.append(labels.index(label))

    return x_data, y_data

def import_data_without_preprocessing(dataset_path, labels, image_size):
    x_data = []
    y_data = []

    for label in labels:
        label_path = os.path.join(dataset_path, label)

        for image in _read_label_images(label_path):
            image = cv2.resize(image, (image_size, image_size))

            x_data.append(image)
            y_data.append(labels.index(label))

    return x_data, y_data


def data_to_negative(data):
    return 255 - np.array(data)


def display_image_grid(images, grid_size=(6, 6), figsize=(10, 10), cmap="gray", title=None):
    total_images = grid_size[0] * grid_size[1]

    if len(images) != total_images:
        raise ValueError(f"Number of images ({len(images)}) does not match the grid size {grid_size}.")

    fig, axes = plt.subplots(*grid_size, figsize=figsize)
    axes = axes.flatten()

    for img, ax in zip(images, axes):
        ax.imshow(img, cmap=cmap)
        ax.axis('off')  # Turn off axis labels
    if title:
        plt.suptitle(title, fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def fit_predict_classifier(model, x_train, y_train, x_test):
    start_time = time.time()
    model.fit(x_train, y_train)
    print("Model trained!")
    elapsed_time = time.time() - start_time
    print("Time for training: " + time.strftime("%H:%M:%S", time.gmtime(elapsed_time)))
    y_pred = model.predict(x_test)
    return y_pred


def evaluate_classifier(model, y_test, y_pred):
    classifier_name = type(model).__name__
    print("Evaluating classifier " + classifier_name)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f'Accuracy: {accuracy * 100:.2f}%')
    print(f'F1-score: {f1}')
    print(classification_report(y_test, y_pred, digits=4))


def plot_confusion_matrix(conf_matrix, classes):
    disp = ConfusionMatrixDisplay(conf_matrix,display_labels=classes)
    disp.plot(colorbar=False, cmap='Blues')
    plt.title("Confusion Matrix")
    plt.show()


def compute_tucker_decomposition(rank, x_data):
    rank_decomposition = rank
    start_time = time.time()
    core, factors = tucker(x_data, rank_decomposition)
    elapsed_time = time.time() - start_time
    print("Time Tucker decomp.: " + time.strftime("%H:%M:%S", time.gmtime(elapsed_time)))
    return core, factors[0], factors[1], factors[2]


def project_on_spatial_factors(x_fold, U0, U1):
    """
    Project a (rows, cols, n_samples) image tensor on the first two Tucker factors
    and return the features in matrix form (n_samples, rank0 * rank1).
    The same projection must be used for training and test samples.
    """
    step1 = tl.tenalg.mode_dot(x_fold, np.linalg.pinv(U0), mode=0)
    step2 = tl.tenalg.mode_dot(step1, np.linalg.pinv(U1), mode=1)
    return tl.unfold(step2, mode=2)


def plot_rank_size(model, f1_list, accuracy_list):
    plt.plot([10, 20, 30, 40, 50], f1_list, 'o-', label='F1-score')
    plt.plot([10, 20, 30, 40, 50], accuracy_list, 'o-', label='Accuracy')
    plt.xlabel('Dim. mode1, mode2 core')
    plt.ylabel('Metrics values')
    plt.legend()
    plt.gcf().set_dpi(600)
    plt.title(type(model).__name__ + " performances after Tucker decomp.")
    plt.show()