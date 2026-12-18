import numpy as np

def matrix_transpose(input_list: list):
    num_rows = len(input_list)
    num_cols = len(input_list[0])
    return [[input_list[j][i] for j in range(num_rows)] for i in range(num_cols)]

def list_norm(input_list: list, norm_type: str = "l2"):
    if norm_type == "l1":
        return sum(np.abs(x) for x in input_list)
    elif norm_type == "l2":
        return np.sqrt(sum(x*x for x in input_list))
    else:
        return max(np.abs(x) for x in input_list)

def matrix_norm(input_matrix: list, norm_type: str = "l2"):
    if norm_type == "l1":
        return sum(list_norm(row, norm_type) for row in input_matrix)
    elif norm_type == "l2":
        return np.sqrt(sum(list_norm(row, norm_type)**2 for row in input_matrix))
    else:
        return max(max(row) for row in input_matrix)

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    num_rows = len(matrix)
    num_cols = len(matrix[0])
    if axis == None:
        norm = matrix_norm(matrix, norm_type)
        normed_matrix = [[matrix[i][j] / norm for j in range(num_cols)] for i in range(num_rows)]
        return np.array(normed_matrix)

    # Hacky: if we are norming columns, just transpose at the start
    # then transpose back at the end
    if axis==0:
        matrix = matrix_transpose(matrix)
    row_norms = [list_norm(row, norm_type) for row in matrix]
    normed_matrix = matrix
    for i in range(len(normed_matrix)):
        for j in range(len(normed_matrix[i])):
            normed_matrix[i][j] = normed_matrix[i][j] / row_norms[i]

    if axis==0:
        normed_matrix = matrix_transpose(normed_matrix)

    print(f"Before trying to replace Nan's, normed matrix is {normed_matrix}")
    # one-off: replace nan's with 0's
    normed_matrix = [[(0 if np.isnan(normed_matrix[i][j]) else normed_matrix[i][j]) for j in range(num_cols)] for i in range(num_rows)]
    print(f"After trying to replace Nan's, normed matrix is {normed_matrix}")

    return np.array(normed_matrix)