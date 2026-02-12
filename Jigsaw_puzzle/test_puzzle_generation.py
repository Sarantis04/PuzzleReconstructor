from src.puzzle_generator import PuzzleGenerator
import cv2
import numpy as np
from pathlib import Path

def main():
    # Create directories
    Path("data/images").mkdir(parents=True, exist_ok=True)
    Path("data/puzzles").mkdir(parents=True, exist_ok=True)
    
    # Create or load a test image
    
    # Option 1: Create a simple gradient image for testing
    # create_test_image()
    
    # Option 2: Use an image    
    
    # Generate puzzle
    print("Generating puzzle...")
    generator = PuzzleGenerator(P=3, Q=3, allow_rotations=False)
    puzzle = generator.generate_puzzle(
        "data/images/sunset.jpg",
        output_dir="data/puzzles/test_001"
    )
    
    print(f"\nGenerated {len(puzzle['tiles'])} pieces")
    print(f"Ground truth saved")
    
    # Visualize
    print("\nVisualizing puzzle pieces...")
    generator.visualize_puzzle(puzzle['tiles'])

def create_test_image():
    """Create a colorful gradient test image"""
    height, width = 300, 400
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Create RGB gradients
    for i in range(height):
        for j in range(width):
            image[i, j, 0] = int(255 * i / height)  # Red gradient
            image[i, j, 1] = int(255 * j / width)   # Green gradient
            image[i, j, 2] = int(255 * (i+j) / (height+width))  # Blue gradient
    
    cv2.imwrite("data/images/gradient_test.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print("Created test image: data/images/gradient_test.png")

if __name__ == "__main__":
    main()