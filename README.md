# PuzzleReconstructor
PuzzleReconstructor

A complete computer vision pipeline for automatic reconstruction of square jigsaw puzzles.

The system combines:
- Classical image descriptors (color histograms, texture features)
- Deep convolutional neural network features (ResNet-based)
- Side-level and tile-level compatibility modeling
- Multi-start greedy reconstruction strategy

The solver achieves perfect reconstruction on small grids (3×3) and high structural consistency on larger grids (5×5), demonstrating strong local adjacency modeling through hybrid feature integration.

Key Features:
- Hybrid descriptor fusion (color, texture, deep CNN)
- Border-aware compatibility scoring
- Weighted multi-descriptor aggregation
- Efficient greedy reconstruction with multiple random initializations
- Quantitative evaluation (placement & neighbor accuracy)
