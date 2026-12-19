"""Constants for Sentinel-2, Sentinel-1, and Clay v1.5 preprocessing."""

import numpy as np

# Clay v1.5 pretrained statistics for Sentinel-2 L2A (10 bands)
CLAY_MEAN = np.array(
    [1105, 1355, 1552, 1887, 2422, 2630, 2743, 2785, 2388, 1835],
    dtype=np.float32,
)
CLAY_STD = np.array(
    [1809, 1757, 1888, 1870, 1732, 1697, 1742, 1648, 1470, 1379],
    dtype=np.float32,
)

# 0-based indices for the 10 Sentinel-2 bands expected by Clay (B02..B08A, B11, B12)
S2_10BANDS_INDICES_0BASE = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]

# Central wavelengths (micrometers) corresponding to the 10 Sentinel-2 bands
S2_WAVELENGTHS = [0.493, 0.560, 0.665, 0.704, 0.740, 0.783, 0.842, 0.865, 1.610, 2.190]

# Clay v1.5 pretrained statistics for Sentinel-1 RTC (VV, VH) — ready for Vietnam Rice DA
S1_MEAN = np.array([-12.113, -18.673], dtype=np.float32)
S1_STD = np.array([8.314, 8.017], dtype=np.float32)
S1_WAVELENGTHS = [3.5, 4.0]

# Valid Sentinel-2 Scene Classification Layer (SCL) classes:
# 4: Vegetation, 5: Bare soils, 6: Water, 7: Unclassified
VALID_SCL_VALUES = (4, 5, 6, 7)

WEATHER_FEATURES = ("Temp_mean", "Temp_max", "Temp_min", "Total_prec")
TEMP_FEATURES = ("Temp_mean", "Temp_max", "Temp_min")

DEM_PREFIXES = ("aspect", "curvature", "dem", "slope", "twi")
YIELD_FILENAME = "mean_scaled_yield_masked_regional_statistical_outlier.tif"
