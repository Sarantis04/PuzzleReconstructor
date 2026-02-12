from src.puzzle_generator import PuzzleGenerator
from src.utils import BorderStripExtractor
from src.features.color import ColorDescriptor
from src.features.texture import TextureDescriptor
from src.features.deep_cnn import DeepCNNDescriptor
import numpy as np
import cv2

def main():
    print("=== Deep Features Test ===\n")
    
    # image = create_test_scene()
    # cv2.imwrite("data/images/test_scene.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    # Generate puzzle
    generator = PuzzleGenerator(P=2, Q=3, allow_rotations=False)
    puzzle = generator.generate_puzzle("data/images/sunset.jpg")
    tiles = puzzle['tiles']
    
    # Initialize descriptors
    color_desc = ColorDescriptor(bins=16)
    texture_desc = TextureDescriptor(scales=[1.0, 2.0])
    deep_desc = DeepCNNDescriptor(model_name='resnet18')
    
    border_extractor = BorderStripExtractor(border_width=5)
    
    print("Extracting features from tiles...\n")
    
    # Extract features for all tiles
    all_features = {
        'color': [],
        'texture': [],
        'deep': []
    }
    
    for i, tile in enumerate(tiles):
        # Whole tile features
        color_feat = color_desc.extract(tile)
        texture_feat = texture_desc.extract(tile)
        deep_feat = deep_desc.extract(tile)
        
        all_features['color'].append(color_feat)
        all_features['texture'].append(texture_feat)
        all_features['deep'].append(deep_feat)
        
        if i == 0:
            print(f"Tile {i} feature dimensions:")
            print(f"  Color:   {len(color_feat)}")
            print(f"  Texture: {len(texture_feat)}")
            print(f"  Deep:    {len(deep_feat)}")
    
    # Compare different feature types
    print("\n=== Feature Comparison ===")
    print("Comparing tiles 0 and 1 (adjacent in original):")
    
    color_sim = color_desc.compute_similarity(all_features['color'][0], all_features['color'][1])
    texture_sim = texture_desc.compute_similarity(all_features['texture'][0], all_features['texture'][1])
    deep_sim = deep_desc.compute_similarity(all_features['deep'][0], all_features['deep'][1])
    
    print(f"  Color similarity:   {color_sim:.4f}")
    print(f"  Texture similarity: {texture_sim:.4f}")
    print(f"  Deep similarity:    {deep_sim:.4f}")
    
    print("\nComparing tiles 0 and 5 (far apart):")
    color_sim2 = color_desc.compute_similarity(all_features['color'][0], all_features['color'][5])
    texture_sim2 = texture_desc.compute_similarity(all_features['texture'][0], all_features['texture'][5])
    deep_sim2 = deep_desc.compute_similarity(all_features['deep'][0], all_features['deep'][5])
    
    print(f"  Color similarity:   {color_sim2:.4f}")
    print(f"  Texture similarity: {texture_sim2:.4f}")
    print(f"  Deep similarity:    {deep_sim2:.4f}")
    
    # Test border-level features
    print("\n=== Border-level Deep Features ===")
    tile0_borders = border_extractor.extract_borders(tiles[0])
    tile1_borders = border_extractor.extract_borders(tiles[1])
    
    deep_right_0 = deep_desc.extract(tile0_borders['right'])
    deep_left_1 = deep_desc.extract(tile1_borders['left'])
    
    border_deep_sim = deep_desc.compute_similarity(deep_right_0, deep_left_1)
    print(f"Deep similarity (adjacent borders): {border_deep_sim:.4f}")

def create_test_scene():
    """Create a more interesting test image with distinct regions."""
    height, width = 300, 450
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Sky (top third) - blue gradient
    sky_height = height // 3
    for i in range(sky_height):
        intensity = int(100 + 155 * (1 - i / sky_height))
        image[i, :] = [100, 150, intensity]
    
    # Grass (middle third) - green
    grass_start = sky_height
    grass_end = 2 * height // 3
    for i in range(grass_start, grass_end):
        image[i, :] = [34, int(139 + 50 * np.random.rand()), 34]
    
    # Ground (bottom third) - brown
    for i in range(grass_end, height):
        image[i, :] = [int(139 + 30 * np.random.rand()), 90, 43]
    
    # Sun
    cv2.circle(image, (width // 4, sky_height // 2), 30, (255, 255, 100), -1)
    
    # Tree
    cv2.rectangle(image, (width // 2 - 10, grass_start + 20, width // 2 + 10, grass_end), 
                  (101, 67, 33), -1)
    cv2.circle(image, (width // 2, grass_start + 15), 40, (34, 139, 34), -1)
    
    # House
    house_x = 3 * width // 4
    house_y = grass_start + 40
    cv2.rectangle(image, (house_x - 30, house_y, house_x + 30, grass_end - 10), 
                  (200, 180, 160), -1)
    # Roof
    pts = np.array([[house_x - 40, house_y], [house_x + 40, house_y], 
                    [house_x, house_y - 30]], np.int32)
    cv2.fillPoly(image, [pts], (180, 60, 60))
    
    return image

if __name__ == "__main__":
    main()