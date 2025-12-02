from PIL import Image
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
import pandas as pd
import os

# Define function to load images and convert to vectors
def load_images_as_vectors(image_paths):
    image_vectors = []
    for img_path in image_paths:
        if img_path.endswith(".pgm"):
            image = Image.open(img_path).resize((64, 64)).convert("L")  # Resize to reduce dimensionality
            img_array = np.array(image).flatten()  # Flatten the image to a 1D array
            image_vectors.append(img_array)
    return image_vectors

# Specify the directory containing the extracted images
extracted_folder = '/Users/hanasimple/Desktop/学习/代码/分布式系统与大数据分析/大作业2/att_faces'  # Replace with your extracted path

# Gather paths for the images, filtering out system files or non-images
image_paths = []
for root, _, files in os.walk(extracted_folder):
    for file in files:
        if file.endswith(".pgm") and not file.startswith("._"):
            image_paths.append(os.path.join(root, file))

# Load image data
image_vectors = load_images_as_vectors(image_paths)

# Apply PCA to reduce dimensionality to 50 components
pca = PCA(n_components=50)
image_vectors_pca = pca.fit_transform(image_vectors)

# Apply KMeans clustering (assuming 40 clusters for the 40 people)
kmeans = KMeans(n_clusters=40, random_state=1)
kmeans_labels = kmeans.fit_predict(image_vectors_pca)

# Apply DBSCAN clustering
dbscan = DBSCAN(eps=5, min_samples=5)  # Parameters like eps and min_samples may need adjustment
dbscan_labels = dbscan.fit_predict(image_vectors_pca)

# Collect results in a DataFrame
results = {
    "KMeans Labels": kmeans_labels,
    "DBSCAN Labels": dbscan_labels
}
results_df = pd.DataFrame(results)

# Display the clustering results
print(results_df.head(10))  # Display the first 10 rows; remove `.head(10)` to view all results