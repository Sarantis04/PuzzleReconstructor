import numpy as np
import cv2
from scipy import ndimage
from typing import List, Tuple

class TextureDescriptor:
    """
    Extracts texture features using filter banks.
    """
    
    def __init__(self, scales: List[float] = [1.0, 2.0, 4.0], 
                 use_gabor: bool = False):
        """
        Args:
            scales: Standard deviations for Gaussian derivative filters
            use_gabor: Whether to use Gabor filters instead
        """
        self.scales = scales
        self.use_gabor = use_gabor
        
        if use_gabor:
            self.filters = self._create_gabor_filters()
        else:
            self.filters = self._create_derivative_filters()
    
    def _create_derivative_filters(self) -> List[np.ndarray]:
        """Create Gaussian derivative filter bank."""
        filters = []
        
        for sigma in self.scales:
            # Create Gaussian kernel
            ksize = int(6 * sigma + 1)
            if ksize % 2 == 0:
                ksize += 1
            
            # Gaussian
            gaussian = cv2.getGaussianKernel(ksize, sigma)
            gaussian_2d = gaussian @ gaussian.T
            
            # First derivatives (approximate with Sobel)
            sobel_x = cv2.Sobel(gaussian_2d, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gaussian_2d, cv2.CV_64F, 0, 1, ksize=3)
            
            filters.append(sobel_x)
            filters.append(sobel_y)
            
            # Laplacian (second derivative)
            laplacian = cv2.Laplacian(gaussian_2d, cv2.CV_64F)
            filters.append(laplacian)
        
        return filters
    
    def _create_gabor_filters(self) -> List[np.ndarray]:
        """Create Gabor filter bank with multiple orientations and frequencies."""
        filters = []
        
        # Parameters
        ksize = 31
        orientations = [0, 45, 90, 135]  # degrees
        frequencies = [0.1, 0.2, 0.4]
        
        for theta in orientations:
            theta_rad = np.deg2rad(theta)
            for freq in frequencies:
                # Create Gabor kernel
                gabor_kernel = cv2.getGaborKernel(
                    (ksize, ksize),
                    sigma=3.0,
                    theta=theta_rad,
                    lambd=1.0/freq,
                    gamma=0.5,
                    psi=0
                )
                filters.append(gabor_kernel)
        
        return filters
    
    def extract(self, region: np.ndarray) -> np.ndarray:
        """
        Extract texture features from a region.
        
        Args:
            region: Image region (h, w, c) or (h, w) for grayscale
            
        Returns:
            Feature vector containing response statistics
        """
        # Convert to grayscale if needed
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            gray = region.astype(np.float32)
        
        # Apply each filter and compute statistics
        features = []
        
        for filt in self.filters:
            # Convolve
            response = cv2.filter2D(gray, -1, filt)
            
            # Compute statistics
            mean_response = np.mean(response)
            std_response = np.std(response)
            energy = np.mean(response ** 2)
            
            features.extend([mean_response, std_response, energy])
        
        feature_vector = np.array(features, dtype=np.float32)
        
        # Normalize
        feature_vector = feature_vector / (np.linalg.norm(feature_vector) + 1e-8)
        
        return feature_vector
    
    def compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """
        Compute similarity between two texture feature vectors.
        """
        # Cosine similarity
        similarity = np.dot(feat1, feat2) / (
            np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-8
        )
        return max(0, similarity)  # Clamp to [0, 1]


if __name__ == "__main__":
    # Test texture descriptor
    print("Testing TextureDescriptor...")
    
    # Create textured patches
    patch1 = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
    patch2 = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
    
    # Add some structure
    for i in range(0, 50, 5):
        patch1[i:i+2, :] = 255
    
    descriptor_gaussian = TextureDescriptor(scales=[1.0, 2.0], use_gabor=False)
    descriptor_gabor = TextureDescriptor(use_gabor=True)
    
    feat1_g = descriptor_gaussian.extract(patch1)
    feat2_g = descriptor_gaussian.extract(patch2)
    
    print(f"Gaussian filters - Feature dimension: {len(feat1_g)}")
    print(f"Similarity: {descriptor_gaussian.compute_similarity(feat1_g, feat2_g):.4f}")
    
    feat1_gab = descriptor_gabor.extract(patch1)
    feat2_gab = descriptor_gabor.extract(patch2)
    
    print(f"\nGabor filters - Feature dimension: {len(feat1_gab)}")
    print(f"Similarity: {descriptor_gabor.compute_similarity(feat1_gab, feat2_gab):.4f}")