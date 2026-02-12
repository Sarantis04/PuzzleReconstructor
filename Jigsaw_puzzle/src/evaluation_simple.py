import numpy as np
from typing import Dict, Tuple

class PuzzleEvaluator:
    """
    Simple, clean evaluator for puzzle reconstruction.
    No shifting - direct comparison only.
    """
    
    def __init__(self, ground_truth: Dict):
        """
        Args:
            ground_truth: Ground truth from puzzle generation
        """
        self.gt = ground_truth
        self.P = ground_truth['P']
        self.Q = ground_truth['Q']
        self.N = self.P * self.Q
        
        # Build tiles-to-pieces mapping from permutation
        self.tiles_to_pieces = {}
        for tiles_idx, piece_idx in enumerate(ground_truth['permutation']):
            self.tiles_to_pieces[tiles_idx] = piece_idx
    
    def evaluate(self, reconstruction: Dict, verbose: bool = False) -> Dict:
        """
        Evaluate reconstruction quality.
        
        Args:
            reconstruction: Dictionary with 'grid' (tiles indices)
            verbose: Print detailed info
            
        Returns:
            Dictionary of metrics
        """
        if 'grid' in reconstruction:
            recon_grid_tiles = reconstruction['grid']
        else:
            recon_grid_tiles = self._placement_to_grid(reconstruction['placement'])
        
        # Convert reconstruction from tiles indices to piece indices
        recon_grid = np.full((self.P, self.Q), -1, dtype=int)
        for r in range(self.P):
            for c in range(self.Q):
                tiles_idx = recon_grid_tiles[r, c]
                if tiles_idx != -1:
                    recon_grid[r, c] = self.tiles_to_pieces[tiles_idx]
        
        # Build ground truth grid (piece indices)
        gt_grid = np.full((self.P, self.Q), -1, dtype=int)
        for piece, (r, c) in self.gt['grid_positions'].items():
            gt_grid[r, c] = piece
        
        if verbose:
            print("\n" + "="*60)
            print("Ground Truth Grid (piece indices):")
            print(gt_grid)
            print("\nReconstruction Grid (piece indices):")
            print(recon_grid)
            print("="*60)
        
        # Compute metrics
        metrics = self._compute_metrics(recon_grid, gt_grid)
        
        return metrics
    
    def _compute_metrics(self, recon_grid: np.ndarray, gt_grid: np.ndarray) -> Dict:
        """
        Compute all metrics by direct comparison.
        """
        # 1. Placement Accuracy: fraction of pieces in correct position
        correct_placements = 0
        for r in range(self.P):
            for c in range(self.Q):
                if recon_grid[r, c] == gt_grid[r, c] and recon_grid[r, c] != -1:
                    correct_placements += 1
        
        placement_accuracy = correct_placements / self.N if self.N > 0 else 0.0
        
        # 2. Neighbor Accuracy: fraction of true adjacencies preserved
        true_adjacencies = self._get_adjacencies(gt_grid)
        recon_adjacencies = self._get_adjacencies(recon_grid)
        
        correct_adjacencies = len(true_adjacencies & recon_adjacencies)
        total_adjacencies = len(true_adjacencies)
        
        neighbor_accuracy = correct_adjacencies / total_adjacencies if total_adjacencies > 0 else 0.0
        
        # 3. Perfect Reconstruction Check
        is_perfect = np.array_equal(recon_grid, gt_grid)
        
        return {
            'placement_accuracy': placement_accuracy,
            'neighbor_accuracy': neighbor_accuracy,
            'correct_placements': correct_placements,
            'total_pieces': self.N,
            'correct_adjacencies': correct_adjacencies,
            'total_adjacencies': total_adjacencies,
            'is_perfect': is_perfect
        }
    
    def _get_adjacencies(self, grid: np.ndarray) -> set:
        """
        Get set of all adjacency pairs in a grid.
        Each pair is represented as a sorted tuple (min_piece, max_piece).
        """
        adjacencies = set()
        
        for r in range(self.P):
            for c in range(self.Q):
                piece = grid[r, c]
                if piece == -1:
                    continue
                
                # Check right neighbor
                if c < self.Q - 1 and grid[r, c + 1] != -1:
                    neighbor = grid[r, c + 1]
                    adjacencies.add(tuple(sorted([piece, neighbor])))
                
                # Check bottom neighbor
                if r < self.P - 1 and grid[r + 1, c] != -1:
                    neighbor = grid[r + 1, c]
                    adjacencies.add(tuple(sorted([piece, neighbor])))
        
        return adjacencies
    
    def _placement_to_grid(self, placement: Dict) -> np.ndarray:
        """Convert placement dictionary to grid."""
        grid = np.full((self.P, self.Q), -1, dtype=int)
        for piece, (r, c) in placement.items():
            if 0 <= r < self.P and 0 <= c < self.Q:
                grid[r, c] = piece
        return grid
    
    def print_report(self, metrics: Dict):
        """Print formatted evaluation report."""
        print("\n" + "="*60)
        print("RECONSTRUCTION EVALUATION")
        print("="*60)
        
        if metrics['is_perfect']:
            print("🎉 PERFECT RECONSTRUCTION! 🎉")
            print("="*60)
        
        print(f"Placement Accuracy:  {metrics['placement_accuracy']*100:6.2f}%")
        print(f"  → {metrics['correct_placements']}/{metrics['total_pieces']} pieces in correct positions")
        
        print(f"\nNeighbor Accuracy:   {metrics['neighbor_accuracy']*100:6.2f}%")
        print(f"  → {metrics['correct_adjacencies']}/{metrics['total_adjacencies']} adjacencies preserved")
        
        print("="*60)
        
        # Rating
        if metrics['is_perfect']:
            rating = "★★★ PERFECT"
            advice = "Congratulations! The puzzle is perfectly solved."
        elif metrics['placement_accuracy'] >= 0.9:
            rating = "★★★ EXCELLENT"
            advice = "Nearly perfect! Just a few pieces misplaced."
        elif metrics['neighbor_accuracy'] >= 0.8:
            rating = "★★☆ VERY GOOD"
            advice = "Most of the puzzle structure is correct."
        elif metrics['neighbor_accuracy'] >= 0.6:
            rating = "★☆☆ GOOD"
            advice = "Reasonable reconstruction, but room for improvement."
        else:
            rating = "⚠ NEEDS IMPROVEMENT"
            advice = "Consider tuning features or trying different images."
        
        print(f"Rating: {rating}")
        print(f"Advice: {advice}")
        print("="*60)
    
    def get_misplaced_pieces(self, reconstruction: Dict) -> list:
        """
        Get list of misplaced pieces with their positions.
        
        Returns:
            List of tuples: (piece_id, reconstructed_pos, correct_pos)
        """
        if 'grid' in reconstruction:
            recon_grid_tiles = reconstruction['grid']
        else:
            recon_grid_tiles = self._placement_to_grid(reconstruction['placement'])
        
        # Convert to piece indices
        recon_grid = np.full((self.P, self.Q), -1, dtype=int)
        for r in range(self.P):
            for c in range(self.Q):
                tiles_idx = recon_grid_tiles[r, c]
                if tiles_idx != -1:
                    recon_grid[r, c] = self.tiles_to_pieces[tiles_idx]
        
        # Build ground truth grid
        gt_grid = np.full((self.P, self.Q), -1, dtype=int)
        for piece, (r, c) in self.gt['grid_positions'].items():
            gt_grid[r, c] = piece
        
        # Find misplaced pieces
        misplaced = []
        for r in range(self.P):
            for c in range(self.Q):
                piece = recon_grid[r, c]
                if piece != -1 and piece != gt_grid[r, c]:
                    correct_pos = self.gt['grid_positions'][piece]
                    misplaced.append((piece, (r, c), correct_pos))
        
        return misplaced


if __name__ == "__main__":
    print("Simple PuzzleEvaluator loaded successfully!")