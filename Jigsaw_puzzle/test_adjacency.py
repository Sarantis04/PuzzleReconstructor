from src.puzzle_generator import PuzzleGenerator
from src.feature_manager import FeatureManager
from src.adjacency import AdjacencyScorer
import numpy as np
import matplotlib.pyplot as plt

def visualize_adjacency_matrix(compatibility, piece_idx=0):
    """Visualize compatibility scores for one piece."""
    sides = ['top', 'right', 'bottom', 'left']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for si, side in enumerate(sides):
        scores = compatibility[piece_idx, si, :, :]
        
        ax = axes[si]
        im = ax.imshow(scores, cmap='hot', aspect='auto')
        ax.set_title(f'Piece {piece_idx} - {side.upper()} side')
        ax.set_xlabel('Other piece side')
        ax.set_ylabel('Other piece index')
        ax.set_xticks(range(4))
        ax.set_xticklabels(sides)
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig('outputs/adjacency_matrix_viz.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved to outputs/adjacency_matrix_viz.png")
    plt.show()

def test_ground_truth_accuracy(compatibility, puzzle):
    """
    Test if ground truth neighbors have high compatibility scores.
    """
    print("\n" + "="*60)
    print("GROUND TRUTH VALIDATION")
    print("="*60)
    
    gt = puzzle['ground_truth']
    P, Q = gt['P'], gt['Q']
    sides = ['top', 'right', 'bottom', 'left']
    
    # Build mapping from position to piece
    pos_to_piece = {pos: piece for piece, pos in gt['grid_positions'].items()}
    
    correct_high_scores = 0
    total_adjacencies = 0
    
    for piece_idx in range(len(puzzle['tiles'])):
        pos = gt['grid_positions'][piece_idx]
        r, c = pos
        
        # Check each side
        neighbors = {
            'top': (r-1, c) if r > 0 else None,
            'bottom': (r+1, c) if r < P-1 else None,
            'left': (r, c-1) if c > 0 else None,
            'right': (r, c+1) if c < Q-1 else None
        }
        
        for side, neighbor_pos in neighbors.items():
            if neighbor_pos is None:
                continue
            
            total_adjacencies += 1
            neighbor_piece = pos_to_piece[neighbor_pos]
            
            # Get the opposite side
            opposite_side = {'top': 'bottom', 'bottom': 'top', 
                           'left': 'right', 'right': 'left'}[side]
            
            side_idx = sides.index(side)
            opposite_idx = sides.index(opposite_side)
            
            score = compatibility[piece_idx, side_idx, neighbor_piece, opposite_idx]
            
            # Get all other scores for this side
            all_scores = compatibility[piece_idx, side_idx, :, :].flatten()
            rank = np.sum(all_scores > score) + 1
            
            print(f"Piece {piece_idx} ({side:6s}) -> Piece {neighbor_piece} ({opposite_side:6s}): "
                  f"score={score:.4f}, rank={rank}/{len(all_scores)}")
            
            # Consider it correct if in top 20%
            if rank <= len(all_scores) * 0.2:
                correct_high_scores += 1
    
    accuracy = correct_high_scores / total_adjacencies if total_adjacencies > 0 else 0
    print(f"\nGround truth adjacencies in top 20%: {correct_high_scores}/{total_adjacencies} "
          f"({accuracy*100:.1f}%)")
    
    return accuracy

def main():
    print("="*60)
    print("FULL ADJACENCY PIPELINE TEST")
    print("="*60)
    
    # Generate puzzle
    generator = PuzzleGenerator(P=2, Q=3, allow_rotations=False)
    
    # Use the test scene or a real image
    try:
        puzzle = generator.generate_puzzle("data/images/sunset.jpg")
    except:
        print("Creating test scene...")
        from test_deep_features import create_test_scene
        import cv2
        scene = create_test_scene()
        cv2.imwrite("data/images/test_scene.png", cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
        puzzle = generator.generate_puzzle("data/images/test_scene.png")
    
    # Extract features
    print("\n" + "="*60)
    feature_manager = FeatureManager(
        use_color=True,
        use_texture=True,
        use_deep=True,
        border_width=5
    )
    features = feature_manager.extract_tile_features(puzzle['tiles'])
    
    # Compute adjacency
    print("\n" + "="*60)
    scorer = AdjacencyScorer(
        feature_manager,
        weights={'color': 1.0, 'texture': 0.8, 'deep': 1.5},
        side_weight=0.7,
        tile_weight=0.3
    )
    compatibility = scorer.compute_adjacency_matrix(features)
    
    # Visualize
    # visualize_adjacency_matrix(compatibility, piece_idx=0)
    
    # Test against ground truth
    accuracy = test_ground_truth_accuracy(compatibility, puzzle)
    
    print(f"\n{'='*60}")
    print(f"TEST SUMMARY")
    print(f"{'='*60}")
    print(f"Puzzle size: {generator.P}x{generator.Q} ({generator.N} pieces)")
    print(f"Ground truth accuracy: {accuracy*100:.1f}%")
    print(f"Status: {'✓ PASS' if accuracy > 0.5 else '✗ NEEDS IMPROVEMENT'}")

if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    main()