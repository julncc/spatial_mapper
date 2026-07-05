import numpy as np

# minMax normalization function
def normalize(
    data: np.ndarray,
    normalizing_factor: float = 1
) -> np.ndarray:
    return normalizing_factor * ((data - data.min())/(data.max()-data.min()))