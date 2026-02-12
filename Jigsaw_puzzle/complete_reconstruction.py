from src.puzzle_generator import PuzzleGenerator
from src.feature_manager import FeatureManager
from src.adjacency import AdjacencyScorer
from src.reconstruction_improved import ImprovedGreedyReconstructor
from src.evaluation_simple import PuzzleEvaluator
import matplotlib.pyplot as plt
import numpy as np
import cv2
import sys
import os
import time
from datetime import datetime

def visualize_complete(puzzle, reconstruction, metrics, output_dir='outputs'):
    """
    Create comprehensive visualization with labels and metrics.
    """
    tiles = puzzle['tiles']
    grid = reconstruction['grid']
    gt = puzzle['ground_truth']
    P, Q = grid.shape
    
    h, w = tiles[0].shape[:2]
    
    # Get tiles-to-pieces mapping
    tiles_to_pieces = {i: gt['permutation'][i] for i in range(len(gt['permutation']))}
    
    # Build ground truth grid (piece indices)
    gt_grid = np.full((P, Q), -1, dtype=int)
    for piece, (r, c) in gt['grid_positions'].items():
        gt_grid[r, c] = piece
    
    # Convert reconstruction to piece indices
    recon_pieces_grid = np.full((P, Q), -1, dtype=int)
    for r in range(P):
        for c in range(Q):
            tiles_idx = grid[r, c]
            if tiles_idx != -1:
                recon_pieces_grid[r, c] = tiles_to_pieces[tiles_idx]
    
    # Build images
    original = puzzle['original_image']
    
    reconstructed = np.zeros((P * h, Q * w, 3), dtype=np.uint8)
    for r in range(P):
        for c in range(Q):
            tiles_idx = grid[r, c]
            if tiles_idx != -1 and tiles_idx < len(tiles):
                reconstructed[r*h:(r+1)*h, c*w:(c+1)*w] = tiles[tiles_idx]
    
    # Create figure
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # === TOP ROW ===
    
    # 1. Original with labels
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(original)
    ax1.set_title("Original Image\n(with piece numbers)", fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    for r in range(P):
        for c in range(Q):
            piece = gt_grid[r, c]
            cx, cy = c * w + w // 2, r * h + h // 2
            
            # Grid lines
            if c > 0:
                ax1.axvline(c * w, color='yellow', linewidth=2, alpha=0.7)
            if r > 0:
                ax1.axhline(r * h, color='yellow', linewidth=2, alpha=0.7)
            
            # Label
            ax1.text(cx, cy, f'{piece}', fontsize=30, color='yellow',
                    ha='center', va='center', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    # 2. Reconstruction with labels
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(reconstructed)
    ax2.set_title("Reconstruction\n(GREEN=correct, RED=wrong)", fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    for r in range(P):
        for c in range(Q):
            piece = recon_pieces_grid[r, c]
            expected = gt_grid[r, c]
            cx, cy = c * w + w // 2, r * h + h // 2
            
            # Grid lines
            if c > 0:
                ax2.axvline(c * w, color='yellow', linewidth=2, alpha=0.7)
            if r > 0:
                ax2.axhline(r * h, color='yellow', linewidth=2, alpha=0.7)
            
            # Color code
            color = 'lime' if piece == expected else 'red'
            
            # Label
            ax2.text(cx, cy, f'{piece}', fontsize=30, color=color,
                    ha='center', va='center', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    # 3. Metrics display
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    
    metrics_text = "RECONSTRUCTION METRICS\n\n"
    metrics_text += "="*30 + "\n\n"
    metrics_text += f"Placement Accuracy:\n"
    metrics_text += f"  {metrics['placement_accuracy']*100:.1f}%\n"
    metrics_text += f"  ({metrics['correct_placements']}/{metrics['total_pieces']} pieces)\n\n"
    metrics_text += f"Neighbor Accuracy:\n"
    metrics_text += f"  {metrics['neighbor_accuracy']*100:.1f}%\n"
    metrics_text += f"  ({metrics['correct_adjacencies']}/{metrics['total_adjacencies']} adjacencies)\n\n"
    metrics_text += "="*30 + "\n\n"
    
    if metrics['placement_accuracy'] >= 0.95:
        rating = "★★★ EXCELLENT!"
        color = 'green'
    elif metrics['neighbor_accuracy'] >= 0.70:
        rating = "★★☆ VERY GOOD"
        color = 'darkgreen'
    elif metrics['neighbor_accuracy'] >= 0.50:
        rating = "★☆☆ GOOD"
        color = 'orange'
    else:
        rating = "⚠ NEEDS WORK"
        color = 'red'
    
    metrics_text += f"Rating: {rating}"
    
    ax3.text(0.1, 0.5, metrics_text, fontsize=13, family='monospace',
            verticalalignment='center', transform=ax3.transAxes,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # === BOTTOM ROW ===
    
    # 4. Side-by-side comparison (no labels)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(original)
    ax4.set_title("Original (clean)", fontsize=12)
    ax4.axis('off')
    
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(reconstructed)
    ax5.set_title("Reconstruction (clean)", fontsize=12)
    ax5.axis('off')
    
    # 5. Grid comparison text
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    ax6.set_xlim(0, 10)
    ax6.set_ylim(0, 10)
    
    grid_text = "GRID COMPARISON\n\n"
    grid_text += "Ground Truth    Reconstruction\n"
    grid_text += "(piece indices) (piece indices)\n\n"
    
    for r in range(P):
        gt_row = " ".join([f"{gt_grid[r, c]:2d}" for c in range(Q)])
        recon_row = " ".join([f"{recon_pieces_grid[r, c]:2d}" for c in range(Q)])
        
        # Mark differences
        marker = "  ✓" if np.array_equal(gt_grid[r], recon_pieces_grid[r]) else "  ✗"
        grid_text += f"[ {gt_row} ]  [ {recon_row} ]{marker}\n"
    
    grid_text += f"\nCorrect pieces: {metrics['correct_placements']}/{metrics['total_pieces']}\n"
    grid_text += f"Correct adjacencies: {metrics['correct_adjacencies']}/{metrics['total_adjacencies']}"
    
    ax6.text(0.1, 0.5, grid_text, fontsize=11, family='monospace',
            verticalalignment='center', transform=ax6.transAxes)
    
    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f'reconstruction_{timestamp}.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {output_path}")
    
    plt.show()
    
    return output_path

def save_reconstruction_data(puzzle, reconstruction, metrics, output_dir='outputs'):
    """
    Save reconstruction data as JSON and reconstructed image.
    """
    import json
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save metrics as JSON
    metrics_copy = metrics.copy()
    if 'best_shift' in metrics_copy:
        metrics_copy['best_shift'] = list(metrics_copy['best_shift'])
    
    json_path = os.path.join(output_dir, f'metrics_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump(metrics_copy, f, indent=2)
    print(f"✓ Metrics saved: {json_path}")
    
    # Save reconstructed image
    tiles = puzzle['tiles']
    grid = reconstruction['grid']
    P, Q = grid.shape
    h, w = tiles[0].shape[:2]
    
    reconstructed = np.zeros((P * h, Q * w, 3), dtype=np.uint8)
    for r in range(P):
        for c in range(Q):
            tiles_idx = grid[r, c]
            if tiles_idx != -1 and tiles_idx < len(tiles):
                reconstructed[r*h:(r+1)*h, c*w:(c+1)*w] = tiles[tiles_idx]
    
    img_path = os.path.join(output_dir, f'reconstructed_{timestamp}.png')
    cv2.imwrite(img_path, cv2.cvtColor(reconstructed, cv2.COLOR_RGB2BGR))
    print(f"✓ Reconstructed image saved: {img_path}")
    
    return json_path, img_path

def main():
    pipeline_start = time.perf_counter()
    print("="*70)
    print("COMPLETE PUZZLE RECONSTRUCTION PIPELINE")
    print("="*70)
    
    # Get image path
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"\nUsing image: {image_path}")
    else:
        print("\nNo image provided. Usage:")
        print("  python complete_reconstruction.py path/to/image.jpg")
        print("\nUsing default test scene...")
        image_path = "data/images/sunset.jpg"
    
    # Create output directory
    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)
    
    # Configuration
    P, Q = 3, 3  # Grid size
    num_attempts = 25
    
    print(f"\nConfiguration:")
    print(f"  Grid size: {P}x{Q}")
    print(f"  Reconstruction attempts: {num_attempts}")
    
    # === PIPELINE ===
    
    print("\n" + "="*70)
    print("[1/5] Generating puzzle...")
    print("="*70)
    generator = PuzzleGenerator(P=P, Q=Q, allow_rotations=False)
    puzzle = generator.generate_puzzle(image_path)
    
    print("\n" + "="*70)
    print("[2/5] Extracting features...")
    print("="*70)
    feature_manager = FeatureManager(
        use_color=True,
        use_texture=True,
        use_deep=True,
        border_width=20
    )
    features = feature_manager.extract_tile_features(puzzle['tiles'])
    
    print("\n" + "="*70)
    print("[3/5] Computing adjacency scores...")
    print("="*70)
    scorer = AdjacencyScorer(
        feature_manager,
        weights={'color': 1, 'texture': 1, 'deep': 1},
        side_weight=0.8,
        tile_weight=0.2
    )
    compatibility = scorer.compute_adjacency_matrix(features)
    
    print("\n" + "="*70)
    print("[4/5] Reconstructing puzzle...")
    print("="*70)

    reconstructor = ImprovedGreedyReconstructor(P, Q, compatibility)
    result = reconstructor.reconstruct(num_attempts=num_attempts)

    print("\n" + "="*70)
    print("[5/5] Evaluating reconstruction...")
    print("="*70)
    evaluator = PuzzleEvaluator(puzzle['ground_truth'])
    metrics = evaluator.evaluate(result, verbose=True)
    evaluator.print_report(metrics)
    
    # === VISUALIZATION & SAVING ===
    
    print("\n" + "="*70)
    print("Generating visualization and saving results...")
    total_time = time.perf_counter() - pipeline_start
    print(f"\nTotal pipeline time: {total_time:.3f} seconds")
    print("="*70)
    
    viz_path = visualize_complete(puzzle, result, metrics, output_dir)
    json_path, img_path = save_reconstruction_data(puzzle, result, metrics, output_dir)
    
    # === SUMMARY ===
    
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Puzzle: {P}x{Q} = {P*Q} pieces")
    print(f"\nResults:")
    print(f"  Placement Accuracy:  {metrics['placement_accuracy']*100:.1f}%")
    print(f"  Neighbor Accuracy:   {metrics['neighbor_accuracy']*100:.1f}%")
    print(f"\nFiles saved:")
    print(f"  - Visualization: {viz_path}")
    print(f"  - Reconstructed image: {img_path}")
    print(f"  - Metrics JSON: {json_path}")
    print("="*70)

if __name__ == "__main__":
    main()