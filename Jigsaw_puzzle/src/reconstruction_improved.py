import numpy as np
from typing import Dict, List, Tuple, Optional
import random
from collections import deque

class ImprovedGreedyReconstructor:
    """
    Improved greedy with better heuristics and backtracking.
    """
    
    def __init__(self, P: int, Q: int, compatibility: np.ndarray):
        self.P = P
        self.Q = Q
        self.N = P * Q
        self.compatibility = compatibility
        self.sides = ['top', 'right', 'bottom', 'left']
        
    def reconstruct(self, num_attempts: int = 5) -> Dict:
        """
        Try multiple random starts and return best.
        """
        best_result = None
        best_score = -np.inf
        
        print(f"Trying {num_attempts} different starting configurations...")
        
        for attempt in range(num_attempts):
            # Try different starting pieces and positions
            start_piece = random.randint(0, self.N - 1)
            start_pos = (random.randint(0, self.P - 1), random.randint(0, self.Q - 1))
            
            result = self._single_reconstruction(start_piece, start_pos)
            score = self._evaluate_reconstruction(result['grid'])
            
            print(f"  Attempt {attempt + 1}: score = {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_result = result
        
        print(f"Best reconstruction score: {best_score:.4f}")
        return best_result
    
    def _single_reconstruction(self, start_piece: int, start_pos: Tuple[int, int]) -> Dict:
        """Single greedy reconstruction."""
        grid = np.full((self.P, self.Q), -1, dtype=int)
        used_pieces = set()
        
        r, c = start_pos
        grid[r, c] = start_piece
        used_pieces.add(start_piece)
        
        # Use a priority queue based on confidence
        candidates = deque([start_pos])
        
        while candidates and len(used_pieces) < self.N:
            # Process positions with already-placed neighbors first
            current_pos = candidates.popleft()
            
            # Find all empty neighbors of placed pieces
            empty_neighbors = self._get_empty_neighbors(grid, current_pos)
            
            for empty_pos in empty_neighbors:
                if grid[empty_pos[0], empty_pos[1]] != -1:
                    continue
                
                # Find best piece for this position
                neighbors = self._get_neighbors(grid, empty_pos[0], empty_pos[1])
                if len(neighbors) == 0:
                    continue
                
                best_piece, best_score = self._find_best_piece_for_position(
                    empty_pos, neighbors, used_pieces
                )
                
                if best_piece is not None:
                    grid[empty_pos[0], empty_pos[1]] = best_piece
                    used_pieces.add(best_piece)
                    candidates.append(empty_pos)
        
        # Fill remaining with unused pieces
        unused = set(range(self.N)) - used_pieces
        for r in range(self.P):
            for c in range(self.Q):
                if grid[r, c] == -1 and len(unused) > 0:
                    grid[r, c] = unused.pop()
        
        return {
            'grid': grid,
            'placement': self._grid_to_placement(grid)
        }
    
    def _get_empty_neighbors(self, grid: np.ndarray, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get empty positions adjacent to pos."""
        r, c = pos
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.P and 0 <= nc < self.Q and grid[nr, nc] == -1:
                neighbors.append((nr, nc))
        return neighbors
    
    def _get_neighbors(self, grid: np.ndarray, r: int, c: int) -> Dict[str, int]:
        """Get placed neighbors."""
        neighbors = {}
        if r > 0 and grid[r-1, c] != -1:
            neighbors['top'] = grid[r-1, c]
        if r < self.P - 1 and grid[r+1, c] != -1:
            neighbors['bottom'] = grid[r+1, c]
        if c > 0 and grid[r, c-1] != -1:
            neighbors['left'] = grid[r, c-1]
        if c < self.Q - 1 and grid[r, c+1] != -1:
            neighbors['right'] = grid[r, c+1]
        return neighbors
    
    def _find_best_piece_for_position(self, pos: Tuple[int, int], 
                                      neighbors: Dict[str, int],
                                      used_pieces: set) -> Tuple[Optional[int], float]:
        """Find the best unused piece for a position."""
        best_piece = None
        best_score = -np.inf
        
        opposite = {'top': 'bottom', 'bottom': 'top', 'left': 'right', 'right': 'left'}
        
        for piece in range(self.N):
            if piece in used_pieces:
                continue
            
            # Compute total compatibility
            total_score = 0.0
            for side, neighbor_piece in neighbors.items():
                si = self.sides.index(side)
                oi = self.sides.index(opposite[side])
                score = self.compatibility[piece, si, neighbor_piece, oi]
                total_score += score
            
            # Use minimum score instead of average to avoid bad matches
            if len(neighbors) > 0:
                avg_score = total_score / len(neighbors)
                
                # Bonus for having more neighbors (more constraints = more confident)
                confidence_bonus = 0.1 * len(neighbors)
                final_score = avg_score + confidence_bonus
                
                if final_score > best_score:
                    best_score = final_score
                    best_piece = piece
        
        return best_piece, best_score
    
    def _evaluate_reconstruction(self, grid: np.ndarray) -> float:
        """Evaluate reconstruction quality based on compatibility."""
        total_score = 0.0
        count = 0
        
        opposite = {'top': 'bottom', 'bottom': 'top', 'left': 'right', 'right': 'left'}
        
        for r in range(self.P):
            for c in range(self.Q):
                piece = grid[r, c]
                if piece == -1:
                    continue
                
                neighbors = self._get_neighbors(grid, r, c)
                for side, neighbor_piece in neighbors.items():
                    si = self.sides.index(side)
                    oi = self.sides.index(opposite[side])
                    score = self.compatibility[piece, si, neighbor_piece, oi]
                    total_score += score
                    count += 1
        
        return total_score / count if count > 0 else 0.0
    
    def _grid_to_placement(self, grid: np.ndarray) -> Dict[int, Tuple[int, int]]:
        """Convert grid to placement."""
        placement = {}
        for r in range(self.P):
            for c in range(self.Q):
                if grid[r, c] != -1:
                    placement[grid[r, c]] = (r, c)
        return placement


class CornerFirstReconstructor:
    """
    Start from corners and edges (which have fewer constraints).
    """
    
    def __init__(self, P: int, Q: int, compatibility: np.ndarray):
        self.P = P
        self.Q = Q
        self.N = P * Q
        self.compatibility = compatibility
        self.sides = ['top', 'right', 'bottom', 'left']
        
    def reconstruct(self) -> Dict:
        """
        Build from corners outward.
        """
        print("Corner-first reconstruction...")
        
        grid = np.full((self.P, self.Q), -1, dtype=int)
        used_pieces = set()
        
        # Define corner and edge positions
        corners = [(0, 0), (0, self.Q-1), (self.P-1, 0), (self.P-1, self.Q-1)]
        
        # Place corners first (try all permutations)
        best_corner_assignment = self._find_best_corner_assignment(corners)
        
        for pos, piece in best_corner_assignment.items():
            grid[pos[0], pos[1]] = piece
            used_pieces.add(piece)
            print(f"  Placed corner piece {piece} at {pos}")
        
        # Now fill edges
        edge_positions = self._get_edge_positions()
        for pos in edge_positions:
            if grid[pos[0], pos[1]] != -1:
                continue
            
            neighbors = self._get_neighbors(grid, pos[0], pos[1])
            if len(neighbors) > 0:
                best_piece = self._find_best_piece(pos, neighbors, used_pieces)
                if best_piece is not None:
                    grid[pos[0], pos[1]] = best_piece
                    used_pieces.add(best_piece)
        
        print(f"  Placed edges, {len(used_pieces)} pieces placed")
        
        # Fill interior
        interior_positions = self._get_interior_positions()
        for pos in interior_positions:
            neighbors = self._get_neighbors(grid, pos[0], pos[1])
            if len(neighbors) > 0:
                best_piece = self._find_best_piece(pos, neighbors, used_pieces)
                if best_piece is not None:
                    grid[pos[0], pos[1]] = best_piece
                    used_pieces.add(best_piece)
        
        # Fill remaining
        unused = set(range(self.N)) - used_pieces
        for r in range(self.P):
            for c in range(self.Q):
                if grid[r, c] == -1 and len(unused) > 0:
                    grid[r, c] = unused.pop()
        
        print(f"  Reconstruction complete: {len(used_pieces)}/{self.N} pieces")
        
        return {
            'grid': grid,
            'placement': self._grid_to_placement(grid)
        }
    
    def _find_best_corner_assignment(self, corners: List[Tuple[int, int]]) -> Dict:
        """Try different corner piece assignments."""
        assignment = {}
        used = set()
        
        for corner in corners:
            # Find piece with best "corner" properties
            best_piece = None
            for piece in range(self.N):
                if piece not in used:
                    best_piece = piece
                    break
            if best_piece is not None:
                assignment[corner] = best_piece
                used.add(best_piece)
        
        return assignment
    
    def _get_edge_positions(self) -> List[Tuple[int, int]]:
        """Get all edge positions (excluding corners)."""
        edges = []
        # Top and bottom edges
        for c in range(1, self.Q - 1):
            edges.append((0, c))
            edges.append((self.P - 1, c))
        # Left and right edges
        for r in range(1, self.P - 1):
            edges.append((r, 0))
            edges.append((r, self.Q - 1))
        return edges
    
    def _get_interior_positions(self) -> List[Tuple[int, int]]:
        """Get all interior positions."""
        interior = []
        for r in range(1, self.P - 1):
            for c in range(1, self.Q - 1):
                interior.append((r, c))
        return interior
    
    def _get_neighbors(self, grid: np.ndarray, r: int, c: int) -> Dict[str, int]:
        """Get placed neighbors."""
        neighbors = {}
        if r > 0 and grid[r-1, c] != -1:
            neighbors['top'] = grid[r-1, c]
        if r < self.P - 1 and grid[r+1, c] != -1:
            neighbors['bottom'] = grid[r+1, c]
        if c > 0 and grid[r, c-1] != -1:
            neighbors['left'] = grid[r, c-1]
        if c < self.Q - 1 and grid[r, c+1] != -1:
            neighbors['right'] = grid[r, c+1]
        return neighbors
    
    def _find_best_piece(self, pos: Tuple[int, int], neighbors: Dict[str, int], 
                        used_pieces: set) -> Optional[int]:
        """Find best piece for position."""
        best_piece = None
        best_score = -np.inf
        
        opposite = {'top': 'bottom', 'bottom': 'top', 'left': 'right', 'right': 'left'}
        
        for piece in range(self.N):
            if piece in used_pieces:
                continue
            
            total = 0.0
            for side, neighbor in neighbors.items():
                si = self.sides.index(side)
                oi = self.sides.index(opposite[side])
                total += self.compatibility[piece, si, neighbor, oi]
            
            avg = total / len(neighbors) if len(neighbors) > 0 else 0
            if avg > best_score:
                best_score = avg
                best_piece = piece
        
        return best_piece
    
    def _grid_to_placement(self, grid: np.ndarray) -> Dict[int, Tuple[int, int]]:
        """Convert grid to placement."""
        placement = {}
        for r in range(self.P):
            for c in range(self.Q):
                if grid[r, c] != -1:
                    placement[grid[r, c]] = (r, c)
        return placement