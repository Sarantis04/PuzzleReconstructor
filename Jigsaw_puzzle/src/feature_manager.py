import numpy as np
from typing import Dict, List, Optional
from src.features.color import ColorDescriptor
from src.features.texture import TextureDescriptor
from src.features.deep_cnn import DeepCNNDescriptor
from src.utils import BorderStripExtractor

class FeatureManager:
    """
    Manages extraction of all feature types for puzzle pieces.
    """
    
    def __init__(self, 
                 use_color: bool = True,
                 use_texture: bool = True,
                 use_deep: bool = True,
                 border_width: int = 5,
                 color_bins: int = 16,
                 texture_scales: List[float] = [1.0, 2.0, 4.0],
                 deep_model: str = 'resnet18'):
        """
        Args:
            use_color: Extract color features
            use_texture: Extract texture features
            use_deep: Extract deep CNN features
            border_width: Width of border strips in pixels
            color_bins: Number of bins for color histograms
            texture_scales: Scales for texture filters
            deep_model: CNN model name
        """
        self.use_color = use_color
        self.use_texture = use_texture
        self.use_deep = use_deep
        
        # Initialize descriptors
        self.border_extractor = BorderStripExtractor(border_width=border_width)
        
        self.descriptors = {}
        if use_color:
            self.descriptors['color'] = ColorDescriptor(bins=color_bins)
        if use_texture:
            self.descriptors['texture'] = TextureDescriptor(scales=texture_scales)
        if use_deep:
            self.descriptors['deep'] = DeepCNNDescriptor(model_name=deep_model)
        
        print(f"FeatureManager initialized with: {list(self.descriptors.keys())}")
    
    def extract_tile_features(self, tiles: List[np.ndarray]) -> Dict:
        """
        Extract features for all tiles (whole pieces and borders).
        
        Args:
            tiles: List of tile images
            
        Returns:
            Dictionary with structure:
            {
                'tile_features': {
                    'color': [...],  # List of feature vectors
                    'texture': [...],
                    'deep': [...]
                },
                'border_features': {
                    'color': [[top, right, bottom, left], ...],  # Per tile
                    'texture': [...],
                    'deep': [...]
                }
            }
        """
        N = len(tiles)
        sides = ['top', 'right', 'bottom', 'left']
        
        # Initialize storage
        features = {
            'tile_features': {desc_name: [] for desc_name in self.descriptors.keys()},
            'border_features': {desc_name: [] for desc_name in self.descriptors.keys()}
        }
        
        print(f"\nExtracting features for {N} tiles...")
        
        for i, tile in enumerate(tiles):
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  Processing tile {i+1}/{N}...")
            
            # Extract whole tile features
            for desc_name, descriptor in self.descriptors.items():
                tile_feat = descriptor.extract(tile)
                features['tile_features'][desc_name].append(tile_feat)
            
            # Extract border features for each side
            borders = self.border_extractor.extract_borders(tile)
            
            for desc_name, descriptor in self.descriptors.items():
                border_feats = {}
                for side in sides:
                    border_feat = descriptor.extract(borders[side])
                    border_feats[side] = border_feat
                features['border_features'][desc_name].append(border_feats)
        
        print("Feature extraction complete!")
        
        # Print feature dimensions
        print("\nFeature dimensions:")
        for desc_name in self.descriptors.keys():
            tile_dim = len(features['tile_features'][desc_name][0])
            border_dim = len(features['border_features'][desc_name][0]['top'])
            print(f"  {desc_name:10s}: tile={tile_dim}, border={border_dim}")
        
        return features
    
    def compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray, 
                          desc_type: str) -> float:
        """
        Compute similarity between two feature vectors.
        
        Args:
            feat1, feat2: Feature vectors
            desc_type: Type of descriptor ('color', 'texture', 'deep')
        """
        descriptor = self.descriptors[desc_type]
        return descriptor.compute_similarity(feat1, feat2)


if __name__ == "__main__":
    from puzzle_generator import PuzzleGenerator
    
    # Generate a test puzzle
    generator = PuzzleGenerator(P=2, Q=2, allow_rotations=False)
    puzzle = generator.generate_puzzle("data/images/test_scene.png")
    
    # Extract features
    feature_manager = FeatureManager(
        use_color=True,
        use_texture=True,
        use_deep=True,
        border_width=5
    )
    
    features = feature_manager.extract_tile_features(puzzle['tiles'])
    
    print("\n" + "="*50)
    print("Feature extraction successful!")
    print(f"Number of tiles: {len(features['tile_features']['color'])}")