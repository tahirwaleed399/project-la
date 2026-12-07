import numpy as np


def manual_svd(matrix):
    """Build SVD using eigenvectors. This project uses square images."""
    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError("This SVD function expects a square image matrix.")

    # 1. Build A transpose times A. np.dot performs matrix multiplication.
    gram_matrix = np.dot(matrix.T, matrix)

    # 2. Use NumPy's eigenvalue solver, then construct the SVD ourselves.
    eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)
    positions = np.argsort(eigenvalues)  # Smallest to largest.

    U = np.zeros((rows, columns))
    V = np.zeros((columns, columns))
    singular_values = np.zeros(columns)
    scaled_vectors = np.zeros((rows, columns))

    # 3. Put the largest components first.
    for column in range(columns):
        position = positions[columns - 1 - column]

        # [:, column] means every row in this one column.
        right_vector = eigenvectors[:, position]
        V[:, column] = right_vector

        # A times v_i equals sigma_i times u_i.
        scaled_vector = np.dot(matrix, right_vector)
        scaled_vectors[:, column] = scaled_vector

        # Its length is sigma_i, equal to sqrt(eigenvalue) in exact math.
        length_squared = np.dot(scaled_vector, scaled_vector)
        singular_values[column] = np.sqrt(length_squared)

    # Tiny values caused by rounding are treated as zero.
    tolerance = singular_values[0] * 1e-12

    # 4. Divide by each singular value to obtain the left vectors.
    for column in range(columns):
        value = singular_values[column]

        if value > tolerance:
            U[:, column] = scaled_vectors[:, column] / value
        else:
            # Avoid division by zero and complete the unit vectors.
            singular_values[column] = 0.0
            U[:, column] = find_remaining_vector(U, column)

    Vt = V.T
    return U, singular_values, Vt


def find_remaining_vector(U, used_columns):
    """Handle a zero singular value using Gram-Schmidt."""
    rows = U.shape[0]

    for row in range(rows):
        vector = np.zeros(rows)
        vector[row] = 1.0

        # Remove parts pointing along the vectors we already have.
        # Repeat twice to reduce rounding error.
        for repeat in range(2):
            for column in range(used_columns):
                existing_vector = U[:, column]
                amount = np.dot(existing_vector, vector)
                vector = vector - amount * existing_vector

        length = np.sqrt(np.dot(vector, vector))

        if length > 1e-10:
            return vector / length

    raise ValueError("Could not find the remaining singular vector.")


def reconstruct_image(U, singular_values, Vt, rank):
    if rank < 1 or rank > len(singular_values):
        raise ValueError("Rank must be between 1 and the image size.")

    # :rank means keep the first 'rank' columns or rows.
    U_small = U[:, :rank]
    Vt_small = Vt[:rank, :]

    # Put the selected singular values on a diagonal matrix.
    S_small = np.zeros((rank, rank))
    for i in range(rank):
        S_small[i, i] = singular_values[i]

    # A_k = U_k times S_k times V_k transpose.
    reconstructed = np.dot(U_small, S_small)
    reconstructed = np.dot(reconstructed, Vt_small)
    reconstructed = np.clip(reconstructed, 0, 255)

    return reconstructed
