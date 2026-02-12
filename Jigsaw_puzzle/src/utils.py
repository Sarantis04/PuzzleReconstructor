import numpy as np
from typing import Tuple, Dict

class BorderStripExtractor:
    """
    Extracts border strips from tiles for side-level feature computation.
    """
    
    def __init__(self, border_width: int = 15):
        """
        Args:
            border_width: Width of the border strip in pixels
        """
        self.wb = border_width
    
    def extract_borders(self, tile: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all four border strips from a tile.
        
        Args:
            tile: Image tile of shape (h, w, c)
            
        Returns:
            Dictionary with keys 'top', 'bottom', 'left', 'right'
        """
        
        borders = {
            'top': tile[:self.wb, :, :],           # Top wb rows
            'bottom': tile[-self.wb:, :, :],       # Bottom wb rows
            'left': tile[:, :self.wb, :],          # Left wb columns
            'right': tile[:, -self.wb:, :]         # Right wb columns
        }
        
        return borders