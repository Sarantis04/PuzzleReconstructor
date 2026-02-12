import numpy as np
import cv2
from typing import Tuple

class ColorDescriptor:
    """
    Extracts color histogram features from image regions.
    """
    
    def __init__(self, bins: int = 16, color_space: str = 'RGB'):
        """
        Args:
            bins: Number of bins per channel
            color_space: 'RGB', 'HSV', or 'LAB'
        """
        self.bins = bins
        self.color_space = color_space
    
    def extract(self, region: np.ndarray) -> np.ndarray:
        """
        Extract color histogram from a region.
        
        Args:
            region: Image region of shape (h, w, 3)
            
        Returns:
            Normalized histogram vector
        """
        # Convert color space if needed
        if self.color_space == 'HSV':
            region = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)
        elif self.color_space == 'LAB':
            region = cv2.cvtColor(region, cv2.COLOR_RGB2LAB)
        # RGB is already in correct space
        
        # Compute histogram for each channel
        histograms = []
        for channel in range(3):
            hist, _ = np.histogram(
                region[:, :, channel],
                bins=self.bins,
                range=(0, 256)
            )
            histograms.append(hist)
        
        # Concatenate and normalize
        feature_vector = np.concatenate(histograms).astype(np.float32)
        feature_vector = feature_vector / (np.sum(feature_vector) + 1e-8)
        
        return feature_vector
    
    def compute_distance(self, hist1: np.ndarray, hist2: np.ndarray, 
                         metric: str = 'chi2') -> float:
        """
        Compute distance between two histograms.
        
        Args:
            hist1, hist2: Histogram vectors
            metric: 'chi2', 'euclidean', or 'intersection'
        """
        if metric == 'chi2':
            # Chi-squared distance
            return 0.5 * np.sum((hist1 - hist2) ** 2 / (hist1 + hist2 + 1e-10))
        elif metric == 'euclidean':
            return np.linalg.norm(hist1 - hist2)
        elif metric == 'intersection':
            # Histogram intersection (similarity, not distance)
            return 1.0 - np.sum(np.minimum(hist1, hist2))
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    def compute_similarity(self, hist1: np.ndarray, hist2: np.ndarray) -> float:
        """
        Compute similarity score (higher = more similar).
        
        Uses Gaussian-like similarity based on chi-squared distance.
        """
        distance = self.compute_distance(hist1, hist2, metric='chi2')
        similarity = np.exp(-distance)
        return similarity


if __name__ == "__main__":
    # Test the color descriptor
    print("Testing ColorDescriptor...")
    
    # Create two similar patches
    patch1 = np.random.randint(100, 150, (20, 20, 3), dtype=np.uint8)
    patch2 = np.random.randint(100, 150, (20, 20, 3), dtype=np.uint8)
    patch3 = np.random.randint(0, 50, (20, 20, 3), dtype=np.uint8)
    
    descriptor = ColorDescriptor(bins=16, color_space='RGB')
    
    hist1 = descriptor.extract(patch1)
    hist2 = descriptor.extract(patch2)
    hist3 = descriptor.extract(patch3)
    
    print(f"Feature dimension: {len(hist1)}")
    print(f"Similarity (similar patches): {descriptor.compute_similarity(hist1, hist2):.4f}")
    print(f"Similarity (different patches): {descriptor.compute_similarity(hist1, hist3):.4f}")