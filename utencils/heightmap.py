import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

# Heightmap parameters
size = 256
max_height = 255

# Generate random terrain
terrain = np.random.rand(size, size)  # random values between 0 and 1

# Smooth it to make hills (optional)
terrain = gaussian_filter(terrain, sigma=8)

# Normalize to 0–255 grayscale
terrain = (terrain - terrain.min()) / (terrain.max() - terrain.min()) * max_height
terrain = terrain.astype(np.uint8)

# Save as PNG
img = Image.fromarray(terrain, mode='L')
img.save("grass_heightmap.png")

print("Saved grass_heightmap.png")
