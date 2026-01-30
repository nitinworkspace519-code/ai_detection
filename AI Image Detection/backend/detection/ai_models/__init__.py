"""
AI Models Package for AI Detection System
==========================================

This package contains all AI and machine learning models used for
detecting AI-generated images and videos.

Modules:
--------
- image_detector: Deep learning models for image analysis
- video_detector: 3D CNN and temporal models for video analysis
- forensic_analyzer: Traditional forensic analysis techniques
- model_loader: Model loading and management utilities

Classes:
--------
- ImageDetector: Main class for image AI detection
- VideoDetector: Main class for video AI detection
- ForensicAnalyzer: Forensic analysis for images/videos
- ModelLoader: Singleton for managing model instances

Usage:
------
    from detection.ai_models import ImageDetector, VideoDetector, ForensicAnalyzer
    
    # Analyze an image
    image_detector = ImageDetector()
    result = image_detector.analyze_image('/path/to/image.jpg')
    
    # Analyze a video
    video_detector = VideoDetector()
    result = video_detector.analyze_video('/path/to/video.mp4')
    
    # Perform forensic analysis
    forensic = ForensicAnalyzer()
    result = forensic.analyze('/path/to/image.jpg')

Configuration:
--------------
Model configurations are loaded from Django settings:
    - AI_MODEL_CONFIG: Dictionary with model parameters
    - USE_GPU: Boolean to enable/disable GPU acceleration
    - GPU_DEVICE_ID: GPU device ID to use

Author: AI Detection System
Version: 1.0.0
License: MIT
"""

from __future__ import absolute_import, unicode_literals

import logging
import warnings

# Suppress unnecessary warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Setup logger for the package
logger = logging.getLogger(__name__)

# Package metadata
__version__ = '1.0.0'
__author__ = 'AI Detection System'
__all__ = [
    # Main classes
    'ImageDetector',
    'VideoDetector',
    'ForensicAnalyzer',
    'ModelLoader',
    
    # Utility functions
    'get_image_detector',
    'get_video_detector',
    'get_forensic_analyzer',
    'check_gpu_availability',
    'get_model_info',
    
    # Constants
    'SUPPORTED_IMAGE_FORMATS',
    'SUPPORTED_VIDEO_FORMATS',
    'MODEL_VERSION',
]

# =============================================================================
# CONSTANTS
# =============================================================================

MODEL_VERSION = '1.0.0'

SUPPORTED_IMAGE_FORMATS = [
    '.jpg', '.jpeg', '.png', '.gif', '.bmp', 
    '.webp', '.tiff', '.tif'
]

SUPPORTED_VIDEO_FORMATS = [
    '.mp4', '.avi', '.mov', '.mkv', '.webm', 
    '.flv', '.wmv', '.m4v'
]

# Analysis types
ANALYSIS_TYPES = {
    'deep_learning': 'Deep Learning Analysis',
    'forensic': 'Forensic Analysis',
    'frequency': 'Frequency Domain Analysis',
    'noise': 'Noise Pattern Analysis',
    'metadata': 'Metadata Analysis',
    'temporal': 'Temporal Analysis (Video)',
    'motion': 'Motion Analysis (Video)',
    'audio': 'Audio Analysis (Video)',
}

# Default weights for combining analysis results
DEFAULT_WEIGHTS = {
    'deep_learning': 0.35,
    'forensic': 0.25,
    'frequency': 0.15,
    'noise': 0.15,
    'metadata': 0.10,
}

# =============================================================================
# LAZY IMPORTS (to avoid circular imports and speed up initial load)
# =============================================================================

_image_detector_instance = None
_video_detector_instance = None
_forensic_analyzer_instance = None
_model_loader_instance = None


def _import_image_detector():
    """Lazy import for ImageDetector"""
    from .image_detector import ImageDetector
    return ImageDetector


def _import_video_detector():
    """Lazy import for VideoDetector"""
    from .video_detector import VideoDetector
    return VideoDetector


def _import_forensic_analyzer():
    """Lazy import for ForensicAnalyzer"""
    from .forensic_analyzer import ForensicAnalyzer
    return ForensicAnalyzer


def _import_model_loader():
    """Lazy import for ModelLoader"""
    from .model_loader import ModelLoader
    return ModelLoader


# =============================================================================
# GETTER FUNCTIONS (Singleton Pattern)
# =============================================================================

def get_image_detector():
    """
    Get singleton instance of ImageDetector.
    
    Returns:
        ImageDetector: Singleton instance
    
    Example:
        >>> detector = get_image_detector()
        >>> result = detector.analyze_image('image.jpg')
    """
    global _image_detector_instance
    
    if _image_detector_instance is None:
        ImageDetector = _import_image_detector()
        _image_detector_instance = ImageDetector()
        logger.info("ImageDetector instance created")
    
    return _image_detector_instance


def get_video_detector():
    """
    Get singleton instance of VideoDetector.
    
    Returns:
        VideoDetector: Singleton instance
    
    Example:
        >>> detector = get_video_detector()
        >>> result = detector.analyze_video('video.mp4')
    """
    global _video_detector_instance
    
    if _video_detector_instance is None:
        VideoDetector = _import_video_detector()
        _video_detector_instance = VideoDetector()
        logger.info("VideoDetector instance created")
    
    return _video_detector_instance


def get_forensic_analyzer():
    """
    Get singleton instance of ForensicAnalyzer.
    
    Returns:
        ForensicAnalyzer: Singleton instance
    
    Example:
        >>> analyzer = get_forensic_analyzer()
        >>> result = analyzer.analyze('image.jpg')
    """
    global _forensic_analyzer_instance
    
    if _forensic_analyzer_instance is None:
        ForensicAnalyzer = _import_forensic_analyzer()
        _forensic_analyzer_instance = ForensicAnalyzer()
        logger.info("ForensicAnalyzer instance created")
    
    return _forensic_analyzer_instance


def get_model_loader():
    """
    Get singleton instance of ModelLoader.
    
    Returns:
        ModelLoader: Singleton instance
    """
    global _model_loader_instance
    
    if _model_loader_instance is None:
        ModelLoader = _import_model_loader()
        _model_loader_instance = ModelLoader()
        logger.info("ModelLoader instance created")
    
    return _model_loader_instance


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def check_gpu_availability():
    """
    Check if GPU is available for deep learning operations.
    
    Returns:
        dict: GPU availability information
            - cuda_available (bool): Whether CUDA is available
            - gpu_count (int): Number of available GPUs
            - gpu_name (str): Name of the primary GPU
            - cuda_version (str): CUDA version
            - cudnn_version (str): cuDNN version
    
    Example:
        >>> gpu_info = check_gpu_availability()
        >>> if gpu_info['cuda_available']:
        ...     print(f"Using GPU: {gpu_info['gpu_name']}")
    """
    gpu_info = {
        'cuda_available': False,
        'gpu_count': 0,
        'gpu_name': None,
        'cuda_version': None,
        'cudnn_version': None,
        'memory_total': None,
        'memory_available': None,
    }
    
    try:
        import torch
        
        gpu_info['cuda_available'] = torch.cuda.is_available()
        
        if gpu_info['cuda_available']:
            gpu_info['gpu_count'] = torch.cuda.device_count()
            gpu_info['gpu_name'] = torch.cuda.get_device_name(0)
            gpu_info['cuda_version'] = torch.version.cuda
            
            # Get cuDNN version
            if torch.backends.cudnn.is_available():
                gpu_info['cudnn_version'] = str(torch.backends.cudnn.version())
            
            # Get memory info
            gpu_info['memory_total'] = torch.cuda.get_device_properties(0).total_memory
            gpu_info['memory_available'] = (
                gpu_info['memory_total'] - torch.cuda.memory_allocated(0)
            )
            
    except ImportError:
        logger.warning("PyTorch not installed, GPU check unavailable")
    except Exception as e:
        logger.error(f"Error checking GPU availability: {e}")
    
    return gpu_info


def get_model_info():
    """
    Get information about loaded models.
    
    Returns:
        dict: Model information including versions and status
    
    Example:
        >>> info = get_model_info()
        >>> print(f"Model version: {info['version']}")
    """
    info = {
        'version': MODEL_VERSION,
        'supported_image_formats': SUPPORTED_IMAGE_FORMATS,
        'supported_video_formats': SUPPORTED_VIDEO_FORMATS,
        'analysis_types': ANALYSIS_TYPES,
        'default_weights': DEFAULT_WEIGHTS,
        'gpu_info': check_gpu_availability(),
        'models_loaded': {
            'image_detector': _image_detector_instance is not None,
            'video_detector': _video_detector_instance is not None,
            'forensic_analyzer': _forensic_analyzer_instance is not None,
        },
    }
    
    return info


def validate_file(file_path, file_type='image'):
    """
    Validate if a file is supported for analysis.
    
    Args:
        file_path (str): Path to the file
        file_type (str): Type of file ('image' or 'video')
    
    Returns:
        tuple: (is_valid, error_message)
    
    Example:
        >>> is_valid, error = validate_file('photo.jpg', 'image')
        >>> if not is_valid:
        ...     print(f"Invalid file: {error}")
    """
    import os
    from pathlib import Path
    
    path = Path(file_path)
    
    # Check if file exists
    if not path.exists():
        return False, f"File not found: {file_path}"
    
    # Check if it's a file (not a directory)
    if not path.is_file():
        return False, f"Path is not a file: {file_path}"
    
    # Get file extension
    ext = path.suffix.lower()
    
    # Check extension based on file type
    if file_type == 'image':
        if ext not in SUPPORTED_IMAGE_FORMATS:
            return False, f"Unsupported image format: {ext}"
    elif file_type == 'video':
        if ext not in SUPPORTED_VIDEO_FORMATS:
            return False, f"Unsupported video format: {ext}"
    else:
        # Check if it matches either type
        if ext not in SUPPORTED_IMAGE_FORMATS + SUPPORTED_VIDEO_FORMATS:
            return False, f"Unsupported file format: {ext}"
    
    # Check file size (not empty)
    if path.stat().st_size == 0:
        return False, "File is empty"
    
    return True, None


def detect_file_type(file_path):
    """
    Detect whether a file is an image or video.
    
    Args:
        file_path (str): Path to the file
    
    Returns:
        str: 'image', 'video', or 'unknown'
    
    Example:
        >>> file_type = detect_file_type('content.mp4')
        >>> print(f"File type: {file_type}")
    """
    from pathlib import Path
    
    ext = Path(file_path).suffix.lower()
    
    if ext in SUPPORTED_IMAGE_FORMATS:
        return 'image'
    elif ext in SUPPORTED_VIDEO_FORMATS:
        return 'video'
    else:
        return 'unknown'


def analyze_file(file_path):
    """
    Analyze a file (image or video) for AI generation.
    Automatically detects file type and uses appropriate detector.
    
    Args:
        file_path (str): Path to the file to analyze
    
    Returns:
        dict: Analysis results
    
    Raises:
        ValueError: If file type is not supported
        FileNotFoundError: If file does not exist
    
    Example:
        >>> result = analyze_file('suspicious_image.jpg')
        >>> print(f"AI Generated: {result['is_ai_generated']}")
        >>> print(f"Confidence: {result['confidence_score']:.2%}")
    """
    # Validate file
    is_valid, error = validate_file(file_path)
    if not is_valid:
        raise ValueError(error)
    
    # Detect file type
    file_type = detect_file_type(file_path)
    
    if file_type == 'image':
        detector = get_image_detector()
        return detector.analyze_image(file_path)
    elif file_type == 'video':
        detector = get_video_detector()
        return detector.analyze_video(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")


# =============================================================================
# CLASS EXPORTS (for direct import)
# =============================================================================

# These are lazy-loaded when accessed
class _LazyLoader:
    """Lazy loader for classes to avoid circular imports"""
    
    def __init__(self, import_func):
        self._import_func = import_func
        self._class = None
    
    def __call__(self, *args, **kwargs):
        if self._class is None:
            self._class = self._import_func()
        return self._class(*args, **kwargs)
    
    def __getattr__(self, name):
        if self._class is None:
            self._class = self._import_func()
        return getattr(self._class, name)


# Create lazy loaders for main classes
ImageDetector = _LazyLoader(_import_image_detector)
VideoDetector = _LazyLoader(_import_video_detector)
ForensicAnalyzer = _LazyLoader(_import_forensic_analyzer)
ModelLoader = _LazyLoader(_import_model_loader)


# =============================================================================
# INITIALIZATION
# =============================================================================

def initialize():
    """
    Initialize the AI models package.
    Called automatically when the package is imported.
    """
    logger.info(f"AI Models Package v{MODEL_VERSION} initialized")
    
    # Check GPU availability
    gpu_info = check_gpu_availability()
    if gpu_info['cuda_available']:
        logger.info(f"GPU available: {gpu_info['gpu_name']}")
    else:
        logger.info("GPU not available, using CPU")


# Run initialization
initialize() 