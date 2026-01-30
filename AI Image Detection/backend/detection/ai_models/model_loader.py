import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import tensorflow as tf
import numpy as np
from django.conf import settings
import logging

logger = logging.getLogger(__name__)


class ModelLoader:
    """Singleton class to load and manage AI models"""
    
    _instance = None
    _models_loaded = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance
    
    @classmethod
    def initialize_models(cls):
        """Initialize all AI models"""
        if not cls._models_loaded:
            instance = cls()
            instance._load_models()
            cls._models_loaded = True
            logger.info("AI models initialized successfully")
    
    def _load_models(self):
        """Load all required models"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Image detection models
        self.image_model = self._load_image_detection_model()
        self.forensic_model = self._load_forensic_model()
        
        # Video detection model
        self.video_model = self._load_video_detection_model()
        
        # Feature extractors
        self.feature_extractor = self._load_feature_extractor()
        
        # Image transformations
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"Models loaded on device: {self.device}")
    
    def _load_image_detection_model(self):
        """Load CNN model for image detection"""
        class ImageDetectionModel(nn.Module):
            def __init__(self):
                super(ImageDetectionModel, self).__init__()
                # Use ResNet50 as base
                self.base_model = models.resnet50(pretrained=True)
                num_features = self.base_model.fc.in_features
                
                # Freeze early layers
                for param in list(self.base_model.parameters())[:-10]:
                    param.requires_grad = False
                
                # Custom classifier for AI detection
                self.base_model.fc = nn.Sequential(
                    nn.Linear(num_features, 512),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, 2),  # AI vs Human
                    nn.Softmax(dim=1)
                )
            
            def forward(self, x):
                return self.base_model(x)
        
        model = ImageDetectionModel().to(self.device)
        model.eval()
        return model
    
    def _load_forensic_model(self):
        """Load forensic analysis model"""
        class ForensicModel(nn.Module):
            def __init__(self):
                super(ForensicModel, self).__init__()
                # CNN for forensic feature extraction
                self.conv_layers = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                )
                
                self.fc_layers = nn.Sequential(
                    nn.Linear(128 * 28 * 28, 256),
                    nn.ReLU(),
                    nn.Dropout(0.4),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, 5),  # 5 forensic features
                )
            
            def forward(self, x):
                x = self.conv_layers(x)
                x = x.view(x.size(0), -1)
                return self.fc_layers(x)
        
        model = ForensicModel().to(self.device)
        model.eval()
        return model
    
    def _load_video_detection_model(self):
        """Load 3D CNN for video detection"""
        class VideoDetectionModel(nn.Module):
            def __init__(self):
                super(VideoDetectionModel, self).__init__()
                # 3D CNN for temporal analysis
                self.conv3d_layers = nn.Sequential(
                    nn.Conv3d(3, 16, kernel_size=(3, 3, 3), padding=1),
                    nn.ReLU(),
                    nn.MaxPool3d((1, 2, 2)),
                    nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1),
                    nn.ReLU(),
                    nn.MaxPool3d((1, 2, 2)),
                    nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1),
                    nn.ReLU(),
                    nn.MaxPool3d((1, 2, 2)),
                )
                
                self.fc_layers = nn.Sequential(
                    nn.Linear(64 * 4 * 28 * 28, 512),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Linear(256, 2),
                    nn.Softmax(dim=1)
                )
            
            def forward(self, x):
                x = self.conv3d_layers(x)
                x = x.view(x.size(0), -1)
                return self.fc_layers(x)
        
        model = VideoDetectionModel().to(self.device)
        model.eval()
        return model
    
    def _load_feature_extractor(self):
        """Load feature extraction model"""
        from torchvision.models import resnet18
        
        model = resnet18(pretrained=True)
        # Remove final classification layer
        model = nn.Sequential(*list(model.children())[:-1])
        model = model.to(self.device)
        model.eval()
        return model
    
    def get_models(self):
        """Get all loaded models"""
        return {
            'image_model': self.image_model,
            'forensic_model': self.forensic_model,
            'video_model': self.video_model,
            'feature_extractor': self.feature_extractor,
            'transform': self.image_transform,
            'device': self.device
        }


# Global model instance
model_loader = ModelLoader()