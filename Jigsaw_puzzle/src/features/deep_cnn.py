import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from typing import List, Tuple
import cv2

class DeepCNNDescriptor:
    """
    Extracts deep features from pre-trained CNN models.
    """
    
    def __init__(self, model_name: str = 'resnet18', layers: List[str] = None, device: str = 'auto'):
        """
        Args:
            model_name: 'resnet18', 'resnet50', 'vgg16', or 'vgg19'
            layers: List of layer names to extract features from (None = use defaults)
            device: 'cuda', 'cpu', or 'auto'
        """
        self.model_name = model_name
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load pre-trained model
        self.model, self.feature_layers = self._load_model(model_name, layers)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define preprocessing transform (ImageNet normalization)
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        print(f"Loaded {model_name} model")
        print(f"Extracting from layers: {self.feature_layers}")
    
    def _load_model(self, model_name: str, layers: List[str] = None):
        """Load pre-trained model and determine feature extraction layers."""
        
        if model_name == 'resnet18':
            model = models.resnet18(pretrained=True)
            default_layers = ['layer2', 'layer3', 'layer4']
        elif model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            default_layers = ['layer2', 'layer3', 'layer4']
        elif model_name == 'vgg16':
            model = models.vgg16(pretrained=True)
            default_layers = ['features.16', 'features.23', 'features.30']
        elif model_name == 'vgg19':
            model = models.vgg19(pretrained=True)
            default_layers = ['features.18', 'features.27', 'features.36']
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        feature_layers = layers if layers is not None else default_layers
        
        return model, feature_layers
    
    def _register_hooks(self, model, layer_names: List[str]):
        """Register forward hooks to extract intermediate features."""
        self.features = {}
        
        def get_activation(name):
            def hook(model, input, output):
                self.features[name] = output.detach()
            return hook
        
        # Register hooks
        for name, module in model.named_modules():
            if name in layer_names:
                module.register_forward_hook(get_activation(name))
    
    def extract(self, region: np.ndarray) -> np.ndarray:
        """
        Extract deep CNN features from an image region.
        
        Args:
            region: Image region (h, w, 3) in RGB format
            
        Returns:
            Concatenated feature vector from multiple layers
        """
        # Ensure RGB format
        if len(region.shape) == 2:
            region = cv2.cvtColor(region, cv2.COLOR_GRAY2RGB)
        
        # Preprocess
        input_tensor = self.preprocess(region)
        input_batch = input_tensor.unsqueeze(0).to(self.device)
        
        # Reset features dict
        self.features = {}
        
        # Register hooks for this forward pass
        self._register_hooks(self.model, self.feature_layers)
        
        # Forward pass
        with torch.no_grad():
            _ = self.model(input_batch)
        
        # Extract and pool features from each layer
        feature_vectors = []
        
        for layer_name in self.feature_layers:
            if layer_name in self.features:
                feature_map = self.features[layer_name]  # Shape: (1, C, H, W)
                
                # Global average pooling
                pooled = torch.nn.functional.adaptive_avg_pool2d(feature_map, (1, 1))
                pooled = pooled.squeeze().cpu().numpy()  # Shape: (C,)
                
                feature_vectors.append(pooled)
        
        # Concatenate features from all layers
        if len(feature_vectors) > 0:
            combined_features = np.concatenate(feature_vectors)
        else:
            raise RuntimeError("No features were extracted!")
        
        # L2 normalize
        combined_features = combined_features / (np.linalg.norm(combined_features) + 1e-8)
        
        return combined_features.astype(np.float32)
    
    def compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """
        Compute cosine similarity between two feature vectors.
        """
        similarity = np.dot(feat1, feat2) / (
            np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-8
        )
        # Map from [-1, 1] to [0, 1]
        return (similarity + 1) / 2
    
    def get_feature_dim(self) -> int:
        """Get the dimension of the extracted feature vector."""
        # Create a dummy input to determine feature dimension
        dummy_region = np.zeros((50, 50, 3), dtype=np.uint8)
        features = self.extract(dummy_region)
        return len(features)


class MultiScaleDeepDescriptor:
    """
    Extracts features at multiple scales for better matching.
    """
    
    def __init__(self, model_name: str = 'resnet18', scales: List[int] = [224, 112]):
        """
        Args:
            model_name: CNN model to use
            scales: List of image sizes to process
        """
        self.model_name = model_name
        self.scales = scales
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        if model_name == 'resnet18':
            self.model = models.resnet18(pretrained=True)
            self.layer_name = 'layer4'
        else:
            raise NotImplementedError(f"Model {model_name} not implemented for multi-scale")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Multi-scale deep descriptor with scales: {scales}")
    
    def extract(self, region: np.ndarray) -> np.ndarray:
        """Extract features at multiple scales."""
        features_all_scales = []
        
        for scale in self.scales:
            # Resize and preprocess
            resized = cv2.resize(region, (scale, scale))
            
            preprocess = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            
            input_tensor = preprocess(resized)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                # Get features from layer4 for ResNet
                x = input_batch
                x = self.model.conv1(x)
                x = self.model.bn1(x)
                x = self.model.relu(x)
                x = self.model.maxpool(x)
                x = self.model.layer1(x)
                x = self.model.layer2(x)
                x = self.model.layer3(x)
                x = self.model.layer4(x)
                
                # Global average pooling
                features = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
                features = features.squeeze().cpu().numpy()
                
                features_all_scales.append(features)
        
        # Concatenate multi-scale features
        combined = np.concatenate(features_all_scales)
        combined = combined / (np.linalg.norm(combined) + 1e-8)
        
        return combined.astype(np.float32)
    
    def compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Cosine similarity."""
        similarity = np.dot(feat1, feat2) / (
            np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-8
        )
        return (similarity + 1) / 2


if __name__ == "__main__":
    # Test deep CNN descriptor
    print("=== Testing DeepCNNDescriptor ===\n")
    
    # Create test patches
    patch1 = np.random.randint(100, 150, (100, 100, 3), dtype=np.uint8)
    patch2 = np.random.randint(100, 150, (100, 100, 3), dtype=np.uint8)
    patch3 = np.random.randint(0, 50, (100, 100, 3), dtype=np.uint8)
    
    # Test single model
    print("Testing ResNet18...")
    descriptor = DeepCNNDescriptor(model_name='resnet18')
    
    feat1 = descriptor.extract(patch1)
    feat2 = descriptor.extract(patch2)
    feat3 = descriptor.extract(patch3)
    
    print(f"Feature dimension: {len(feat1)}")
    print(f"Similarity (similar patches): {descriptor.compute_similarity(feat1, feat2):.4f}")
    print(f"Similarity (different patches): {descriptor.compute_similarity(feat1, feat3):.4f}")
    
    print("\n" + "="*50)
    print("Testing Multi-scale descriptor...")
    ms_descriptor = MultiScaleDeepDescriptor(scales=[224, 112])
    
    feat1_ms = ms_descriptor.extract(patch1)
    feat2_ms = ms_descriptor.extract(patch2)
    
    print(f"Multi-scale feature dimension: {len(feat1_ms)}")
    print(f"Similarity: {ms_descriptor.compute_similarity(feat1_ms, feat2_ms):.4f}")