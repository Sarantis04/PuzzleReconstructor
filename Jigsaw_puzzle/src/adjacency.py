import numpy as np
from typing import Dict, List, Tuple, Optional

class AdjacencyScorer:
    """
    Computes compatibility scores between puzzle piece sides.
    """
    
    def __init__(self, 
                 feature_manager,
                 weights: Optional[Dict[str, float]] = None,
                 side_weight: float = 0.7,
                 tile_weight: float = 0.3):
        """
        Args:
            feature_manager: FeatureManager instance
            weights: Weights for each descriptor type {'color': w1, 'texture': w2, 'deep': w3}
            side_weight: Weight for side-level features (vs tile-level)
            tile_weight: Weight for tile-level features (vs side-level)
        """
        self.feature_manager = feature_manager
        self.side_weight = side_weight
        self.tile_weight = tile_weight
        
        # Default weights if not provided
        if weights is None:
            self.weights = {
                'color': 1.0,
                'texture': 0.8,
                'deep': 1.2
            }
        else:
            self.weights = weights
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}
        
        print(f"AdjacencyScorer initialized")
        print(f"  Descriptor weights: {self.weights}")
        print(f"  Side/Tile weights: {side_weight:.2f}/{tile_weight:.2f}")
    
    def compute_adjacency_matrix(self, features: Dict) -> np.ndarray:
        """
        Compute full adjacency compatibility matrix.
        
        Args:
            features: Feature dictionary from FeatureManager
            
        Returns:
            4D array of shape (N, 4, N, 4) where:
            - scores[i, s, j, t] = compatibility of side s of piece i with side t of piece j
            - s, t ∈ {0:top, 1:right, 2:bottom, 3:left}
        """
        N = len(features['tile_features']['color'])
        sides = ['top', 'right', 'bottom', 'left']
        
        # Initialize compatibility matrix
        compatibility = np.zeros((N, 4, N, 4), dtype=np.float32)
        
        print(f"\nComputing adjacency matrix for {N} pieces...")
        
        for i in range(N):
            if (i + 1) % 5 == 0:
                print(f"  Processing piece {i+1}/{N}...")
            
            for si, side_i in enumerate(sides):
                for j in range(N):
                    if i == j:
                        continue  # Skip self-comparison
                    
                    for sj, side_j in enumerate(sides):
                        # Only compute if sides could actually be adjacent
                        # (opposite sides: right-left, top-bottom, etc.)
                        if not self._are_compatible_sides(side_i, side_j):
                            continue
                        
                        score = self._compute_side_pair_score(
                            features, i, side_i, j, side_j
                        )
                        compatibility[i, si, j, sj] = score
        
        print("Adjacency matrix computed!")
        return compatibility
    
    def _are_compatible_sides(self, side1: str, side2: str) -> bool:
        """Check if two sides could be adjacent (must be opposite)."""
        opposite_pairs = [
            ('right', 'left'),
            ('left', 'right'),
            ('top', 'bottom'),
            ('bottom', 'top')
        ]
        return (side1, side2) in opposite_pairs
    
    def _compute_side_pair_score(self, features: Dict, 
                                  i: int, side_i: str,
                                  j: int, side_j: str) -> float:
        """
        Compute compatibility score between two specific sides.
        
        Combines:
        1. Side-level features (border similarity)
        2. Tile-level features (global piece similarity)
        """
        total_score = 0.0
        
        for desc_type in self.feature_manager.descriptors.keys():
            # Side-level similarity
            border_i = features['border_features'][desc_type][i][side_i]
            border_j = features['border_features'][desc_type][j][side_j]
            side_sim = self.feature_manager.compute_similarity(
                border_i, border_j, desc_type
            )
            
            # Tile-level similarity
            tile_i = features['tile_features'][desc_type][i]
            tile_j = features['tile_features'][desc_type][j]
            tile_sim = self.feature_manager.compute_similarity(
                tile_i, tile_j, desc_type
            )
            
            # Weighted combination
            combined_sim = (
                self.side_weight * side_sim + 
                self.tile_weight * tile_sim
            )
            
            # Add to total with descriptor weight
            total_score += self.weights[desc_type] * combined_sim
        
        return total_score
    
    def get_best_matches(self, compatibility: np.ndarray, 
                         piece_idx: int, side: str, 
                         top_k: int = 5) -> List[Tuple[int, str, float]]:
        """
        Get the top-k best matching pieces for a given piece and side.
        
        Args:
            compatibility: Adjacency matrix
            piece_idx: Index of the piece
            side: Side name ('top', 'right', 'bottom', 'left')
            top_k: Number of top matches to return
            
        Returns:
            List of (piece_idx, side, score) tuples
        """
        sides = ['top', 'right', 'bottom', 'left']
        side_idx = sides.index(side)
        
        # Get all scores for this piece-side
        scores = compatibility[piece_idx, side_idx, :, :]
        
        # Flatten and get top-k
        N = scores.shape[0]
        flat_scores = scores.flatten()
        top_indices = np.argsort(flat_scores)[-top_k:][::-1]
        
        matches = []
        for idx in top_indices:
            other_piece = idx // 4
            other_side = idx % 4
            score = flat_scores[idx]
            
            if score > 0:  # Only return non-zero scores
                matches.append((other_piece, sides[other_side], score))
        
        return matches


if __name__ == "__main__":
    from puzzle_generator import PuzzleGenerator
    from feature_manager import FeatureManager
    
    print("=== Testing Adjacency Scorer ===\n")
    
    # Generate puzzle
    generator = PuzzleGenerator(P=2, Q=3, allow_rotations=False)
    puzzle = generator.generate_puzzle("data/images/test_scene.png")
    
    # Extract features
    feature_manager = FeatureManager(
        use_color=True,
        use_texture=True,
        use_deep=True
    )
    features = feature_manager.extract_tile_features(puzzle['tiles'])
    
    # Compute adjacency
    scorer = AdjacencyScorer(feature_manager)
    compatibility = scorer.compute_adjacency_matrix(features)
    
    print(f"\nCompatibility matrix shape: {compatibility.shape}")
    print(f"Non-zero entries: {np.count_nonzero(compatibility)}")
    print(f"Max compatibility score: {np.max(compatibility):.4f}")
    print(f"Mean compatibility score: {np.mean(compatibility[compatibility > 0]):.4f}")
    
    # Test: Find best matches for piece 0, right side
    print("\n" + "="*50)
    print("Best matches for Piece 0, RIGHT side:")
    matches = scorer.get_best_matches(compatibility, 0, 'right', top_k=5)
    for other_piece, other_side, score in matches:
        print(f"  Piece {other_piece} ({other_side:8s}): {score:.4f}")
    
    # Check ground truth
    gt = puzzle['ground_truth']
    print("\nGround truth check:")
    print(f"Piece 0 original position: {gt['grid_positions'][0]}")
    print("In a 2x3 grid (P=2, Q=3), piece 0 is at (0,0), so its right neighbor should be piece 1")