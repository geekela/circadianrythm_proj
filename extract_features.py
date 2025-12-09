"""
Preprocessing script for Circadian Rhythm in the Brain dataset
Extracts image-level features from .npz files and saves as CSV for R analysis

Run this script in the same directory as your Kaggle data files.
"""

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import skew, kurtosis

# --- Configuration ---
DATA_DIR = "."  # Change this to your data directory path
OUTPUT_FILE = "circadian_features.csv"

# --- Load metadata ---
print("Loading metadata...")
metadata = pd.read_csv(f"{DATA_DIR}/data141110.csv")
print(f"  Found {len(metadata)} frames")

# --- Load images from .npz files ---
print("Loading images from .npz files...")
flo_image_1 = np.load(f"{DATA_DIR}/flo_image_1.npz")
flo_image_2 = np.load(f"{DATA_DIR}/flo_image_2.npz")

image_ids = np.concatenate([flo_image_1['image_ids'], flo_image_2['image_ids']])
images = np.concatenate([flo_image_1['image_stack'], flo_image_2['image_stack']])

print(f"  Loaded {len(images)} images with shape {images[0].shape}")

del flo_image_1, flo_image_2  # Free memory

# --- Feature extraction functions ---
def extract_features(img):
    """Extract morphological/intensity features from a single image"""
    features = {}
    
    # Basic intensity statistics
    features['mean_intensity'] = np.mean(img)
    features['std_intensity'] = np.std(img)
    features['min_intensity'] = np.min(img)
    features['max_intensity'] = np.max(img)
    features['median_intensity'] = np.median(img)
    
    # Distribution shape
    flat = img.flatten()
    features['skewness'] = skew(flat)
    features['kurtosis'] = kurtosis(flat)
    
    # Intensity percentiles
    features['pct_25'] = np.percentile(img, 25)
    features['pct_75'] = np.percentile(img, 75)
    features['pct_95'] = np.percentile(img, 95)
    features['iqr'] = features['pct_75'] - features['pct_25']
    
    # Dynamic range
    features['dynamic_range'] = features['max_intensity'] - features['min_intensity']
    features['coef_variation'] = features['std_intensity'] / features['mean_intensity'] if features['mean_intensity'] > 0 else 0
    
    # Spatial features (texture-like)
    # Gradient magnitude (edge content)
    grad_x = ndimage.sobel(img.astype(float), axis=0)
    grad_y = ndimage.sobel(img.astype(float), axis=1)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    features['mean_gradient'] = np.mean(grad_mag)
    features['std_gradient'] = np.std(grad_mag)
    
    # Local variance (texture roughness)
    local_mean = ndimage.uniform_filter(img.astype(float), size=5)
    local_var = ndimage.uniform_filter((img.astype(float) - local_mean)**2, size=5)
    features['mean_local_variance'] = np.mean(local_var)
    
    # High intensity region analysis (SCN regions)
    threshold = np.percentile(img, 90)
    bright_mask = img > threshold
    features['bright_region_fraction'] = np.sum(bright_mask) / img.size
    features['bright_region_mean'] = np.mean(img[bright_mask]) if np.any(bright_mask) else 0
    
    # Entropy-like measure
    hist, _ = np.histogram(img.flatten(), bins=50, density=True)
    hist = hist[hist > 0]  # Remove zeros
    features['entropy'] = -np.sum(hist * np.log2(hist))
    
    return features

# --- Extract features for all images ---
print("Extracting features from all images...")
all_features = []

for i, img in enumerate(images):
    if i % 200 == 0:
        print(f"  Processing image {i+1}/{len(images)}...")
    
    features = extract_features(img)
    features['image_id'] = image_ids[i]
    all_features.append(features)

# --- Create DataFrame and merge with metadata ---
print("Creating feature DataFrame...")
features_df = pd.DataFrame(all_features)

# Extract the image number from image_id (e.g., '141110A3.0040' -> 40)
features_df['image_id'] = features_df['image_id'].apply(lambda x: int(x.split('.')[-1]))

# Merge with metadata to get time information
merged_df = metadata.merge(
    features_df, 
    left_on='Image.No.', 
    right_on='image_id',
    how='inner'
)

# Add derived time columns
merged_df['Time.hrs.mod24'] = merged_df['Time.hrs.'] % 24  # Hour of day (0-24)
merged_df['Day'] = (merged_df['Time.hrs.'] // 24).astype(int) + 1  # Day number

# Calculate ZT (Zeitgeber Time) - assuming ZT0 = lights on at some hour
# This dataset appears to start around hour 4, so let's use modulo 24
merged_df['ZT'] = merged_df['Time.hrs.mod24']

print(f"  Final dataset: {len(merged_df)} rows, {len(merged_df.columns)} columns")

# --- Save to CSV ---
print(f"Saving to {OUTPUT_FILE}...")
merged_df.to_csv(OUTPUT_FILE, index=False)
print("Done!")

# --- Print summary ---
print("\n=== Feature Summary ===")
print(f"Time range: {merged_df['Time.hrs.'].min():.1f} to {merged_df['Time.hrs.'].max():.1f} hours")
print(f"Number of days: {merged_df['Day'].max()}")
print(f"\nExtracted features:")
feature_cols = [c for c in merged_df.columns if c not in ['Image.No.', 'Frame.No', 'Time.hrs.', 'image_id', 'Time.hrs.mod24', 'Day', 'ZT']]
for col in feature_cols:
    print(f"  - {col}")
