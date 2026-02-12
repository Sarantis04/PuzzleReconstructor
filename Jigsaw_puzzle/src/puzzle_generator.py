import numpy as np
import cv2
from pathlib import Path
import json
from typing import Tuple, List, Dict
import random


class PuzzleGenerator:
    """
    Generates jigsaw puzzles by segmenting images into tiles,
    shuffling them, and optionally rotating them.
    """
    
    def __init__(self, P: int, Q: int, allow_rotations: bool = False):
        """
        Args:
            P: Number of rows in the puzzle grid
            Q: Number of columns in the puzzle grid
            allow_rotations: Whether to apply random rotations to pieces
        """
        self.P = P
        self.Q = Q
        self.N = P * Q  # Total number of pieces
        self.allow_rotations = allow_rotations
        self.rotation_angles = [0, 90, 180, 270]  # Allowed rotations in degrees
        
    def generate_puzzle(self, image_path: str, output_dir: str = None) -> Dict:
        """
        Generate a puzzle from an image.
        
        Args:
            image_path: Path to the input image
            output_dir: Directory to save puzzle pieces (optional)
            
        Returns:
            Dictionary containing puzzle information
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
        H, W, C = image.shape
        
        # Calculate tile dimensions
        h = H // self.P
        w = W // self.Q
        
        # Crop image to fit exact grid
        image = image[:h*self.P, :w*self.Q, :]
        H, W = h * self.P, w * self.Q
        
        print(f"Image size: {H}x{W}, Tile size: {h}x{w}")
        print(f"Grid: {self.P}x{self.Q}, Total pieces: {self.N}")
        
        # Extract tiles
        tiles = []
        ground_truth = {
            'grid_positions': {},  # k -> (r, c)
            'rotations': {},       # k -> rotation angle
            'permutation': [],     # shuffled order
            'h': h,
            'w': w,
            'P': self.P,
            'Q': self.Q,
            'image_shape': (H, W, C)
        }
        
        k = 0
        for r in range(self.P):
            for c in range(self.Q):
                # Extract tile
                tile = image[r*h:(r+1)*h, c*w:(c+1)*w, :]
                
                # Store ground truth position
                ground_truth['grid_positions'][k] = (r, c)
                
                tiles.append(tile)
                k += 1
        
        # Shuffle tiles
        permutation = list(range(self.N))
        random.shuffle(permutation)
        ground_truth['permutation'] = permutation
        
        # Apply rotations
        shuffled_tiles = []
        for k in permutation:
            tile = tiles[k].copy()
            
            if self.allow_rotations:
                rotation = random.choice(self.rotation_angles)
            else:
                rotation = 0
                
            ground_truth['rotations'][k] = rotation
            
            # Apply rotation
            if rotation == 90:
                tile = cv2.rotate(tile, cv2.ROTATE_90_CLOCKWISE)
            elif rotation == 180:
                tile = cv2.rotate(tile, cv2.ROTATE_180)
            elif rotation == 270:
                tile = cv2.rotate(tile, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            shuffled_tiles.append(tile)
        
        # Save if output directory specified
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save individual pieces
            for idx, tile in enumerate(shuffled_tiles):
                piece_path = output_path / f"piece_{idx:03d}.png"
                cv2.imwrite(str(piece_path), cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))
            
            # Save ground truth
            gt_path = output_path / "ground_truth.json"
            with open(gt_path, 'w') as f:
                json.dump(ground_truth, f, indent=2)
            
            print(f"Saved {self.N} pieces to {output_dir}")
        
        return {
            'tiles': shuffled_tiles,
            'ground_truth': ground_truth,
            'original_image': image
        }
    
    def visualize_puzzle(self, tiles: List[np.ndarray], grid_size: Tuple[int, int] = None):
        """
        Visualize puzzle pieces in a grid layout.
        
        Args:
            tiles: List of tile images
            grid_size: (rows, cols) for display grid. If None, uses puzzle dimensions.
        """
        import matplotlib.pyplot as plt
        
        if grid_size is None:
            grid_size = (self.P, self.Q)
        
        rows, cols = grid_size
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1 or cols == 1:
            axes = axes.reshape(rows, cols)
        
        for idx, tile in enumerate(tiles):
            if idx >= rows * cols:
                break
            r, c = idx // cols, idx % cols
            axes[r, c].imshow(tile)
            axes[r, c].set_title(f"Piece {idx}", fontsize=8)
            axes[r, c].axis('off')
        
        # Hide unused subplots
        for idx in range(len(tiles), rows * cols):
            r, c = idx // cols, idx % cols
            axes[r, c].axis('off')
        
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Test the puzzle generator
    generator = PuzzleGenerator(P=4, Q=4, allow_rotations=False)
    
    # Test image generation
    #test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    #cv2.imwrite("data/images/test.png", test_image)
    
    # Generate puzzle
    puzzle = generator.generate_puzzle(
        "data/images/sunset.jpg",
        output_dir="data/puzzles/test_puzzle"
    )
    
    # Visualize
    generator.visualize_puzzle(puzzle['tiles'])