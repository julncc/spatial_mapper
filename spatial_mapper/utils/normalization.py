import numpy as np

# minMax normalization function
def normalize(
    data: np.ndarray,
    normalizing_factor: float = 1, max_value: float = None, min_value: float = None
) -> np.ndarray:
    if max_value is None:
        max_value = data.max()
    if min_value is None:
        min_value = data.min()
    return normalizing_factor * ((data - min_value)/(max_value - min_value))