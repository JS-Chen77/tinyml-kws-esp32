# Imports
from typing import Dict
import tensorflow as tf

# Further imports are NOT allowed, please use the APIs in `tf`, `tf.keras` and `tf.keras.backend`!


def recall(matrix: tf.Tensor, idx: int) -> tf.Tensor:
    """Calclate the recall metric for a given confusion matrix and category.

    Arguments
    ---------
    matrix : tensorflow.Tensor
        The confusion matrix for the trained model. (rows: real labels, cols: predicted labels)
    idx : int
        The category index (0: silence, 1: unknown, 2: ...)

    Returns
    -------
    recall : tensorflow.Tensor
        The calculated recall value (between 0 and 1)
    """

    recall = None

    correct = matrix[idx, idx]
    actual_total = tf.reduce_sum(matrix[idx, :])
    recall = tf.math.divide_no_nan(tf.cast(correct, tf.float32), tf.cast(actual_total, tf.float32))

    return recall


def precision(matrix: tf.Tensor, idx: int) -> tf.Tensor:
    """Calclate the precision metric for a given confusion matrix and category.

    Arguments
    ---------
    matrix : tensorflow.Tensor
        The confusion matrix for the trained model. (rows: real labels, cols: predicted labels)
    idx : int
        The category index (0: silence, 1: unknown, 2: ...)

    Returns
    -------
    recall : tensorflow.Tensor
        The calculated precision value (between 0 and 1)
    """

    precision = None

    total = tf.reduce_sum(matrix[:, idx])
    correct = matrix[idx, idx]
    precision = tf.math.divide_no_nan(tf.cast(correct, tf.float32), tf.cast(total, tf.float32))

    return precision


def f1_score(matrix: tf.Tensor, idx: int) -> tf.Tensor:
    """Calclate the f1_score metric for a given confusion matrix and category.

    Arguments
    ---------
    matrix : tensorflow.Tensor
        The confusion matrix for the trained model. (rows: real labels, cols: predicted labels)
    idx : int
        The category index (0: silence, 1: unknown, 2: ...)

    Returns
    -------
    recall : tensorflow.Tensor
        The calculated f1_score value (between 0 and 1)
    """

    f1_score = None

    p = precision(matrix, idx)
    r = recall(matrix, idx)
    f1_score = tf.math.divide_no_nan(2 * p * r, p + r)

    return f1_score


def get_student_metrics(matrix: tf.Tensor, idx) -> Dict[str, tf.Tensor]:
    ret = {
        "recall": recall(matrix, idx),
        "precision": precision(matrix, idx),
        "f1_score": f1_score(matrix, idx),
    }
    return {key: value.numpy() for key, value in ret.items() if value is not None}
