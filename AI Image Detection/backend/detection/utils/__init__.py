"""
Detection Utilities Package
===========================

This package provides utility functions and classes for the AI Detection system.

Modules:
--------
- feature_extractors: Extract features from images/videos for analysis
- file_handlers: Handle file uploads, validation, and processing
- visualizations: Generate visualizations for analysis results

Usage:
------
    from detection.utils import (
        FeatureExtractor,
        FileHandler,
        Visualizer,
        validate_file,
        generate_thumbnail,
        extract_features,
        create_ela_visualization,
    )

    # Validate and process uploaded file
    handler = FileHandler()
    is_valid, error = handler.validate_file(uploaded_file)
    
    # Extract features for analysis
    extractor = FeatureExtractor()
    features = extractor.extract_all_features(image_path)
    
    # Generate visualizations
    visualizer = Visualizer()
    ela_image = visualizer.create_ela_visualization(image_path)

Author: AI Detection System
Version: 1.0.0
"""

from __future__ import absolute_import, unicode_literals

import logging

# Setup logger
logger = logging.getLogger(__name__)

# Version info
__version__ = '1.0.0'
__author__ = 'AI Detection System'

# =============================================================================
# LAZY IMPORTS
# =============================================================================

def _import_feature_extractors():
    """Lazy import for feature extractors module"""
    from .feature_extractors import (
        FeatureExtractor,
        ColorFeatureExtractor,
        TextureFeatureExtractor,
        NoiseFeatureExtractor,
        FrequencyFeatureExtractor,
        EdgeFeatureExtractor,
        StatisticalFeatureExtractor,
        extract_all_features,
        extract_color_features,
        extract_texture_features,
        extract_noise_features,
    )
    return {
        'FeatureExtractor': FeatureExtractor,
        'ColorFeatureExtractor': ColorFeatureExtractor,
        'TextureFeatureExtractor': TextureFeatureExtractor,
        'NoiseFeatureExtractor': NoiseFeatureExtractor,
        'FrequencyFeatureExtractor': FrequencyFeatureExtractor,
        'EdgeFeatureExtractor': EdgeFeatureExtractor,
        'StatisticalFeatureExtractor': StatisticalFeatureExtractor,
        'extract_all_features': extract_all_features,
        'extract_color_features': extract_color_features,
        'extract_texture_features': extract_texture_features,
        'extract_noise_features': extract_noise_features,
    }


def _import_file_handlers():
    """Lazy import for file handlers module"""
    from .file_handlers import (
        FileHandler,
        ImageHandler,
        VideoHandler,
        validate_file,
        validate_image,
        validate_video,
        generate_thumbnail,
        get_image_metadata,
        get_video_metadata,
        save_uploaded_file,
        cleanup_temp_files,
    )
    return {
        'FileHandler': FileHandler,
        'ImageHandler': ImageHandler,
        'VideoHandler': VideoHandler,
        'validate_file': validate_file,
        'validate_image': validate_image,
        'validate_video': validate_video,
        'generate_thumbnail': generate_thumbnail,
        'get_image_metadata': get_image_metadata,
        'get_video_metadata': get_video_metadata,
        'save_uploaded_file': save_uploaded_file,
        'cleanup_temp_files': cleanup_temp_files,
    }


def _import_visualizations():
    """Lazy import for visualizations module"""
    from .visualizations import (
        Visualizer,
        ELAVisualizer,
        NoiseVisualizer,
        FrequencyVisualizer,
        HeatmapVisualizer,
        create_ela_visualization,
        create_noise_map,
        create_frequency_spectrum,
        create_analysis_heatmap,
        create_comparison_image,
        create_report_charts,
    )
    return {
        'Visualizer': Visualizer,
        'ELAVisualizer': ELAVisualizer,
        'NoiseVisualizer': NoiseVisualizer,
        'FrequencyVisualizer': FrequencyVisualizer,
        'HeatmapVisualizer': HeatmapVisualizer,
        'create_ela_visualization': create_ela_visualization,
        'create_noise_map': create_noise_map,
        'create_frequency_spectrum': create_frequency_spectrum,
        'create_analysis_heatmap': create_analysis_heatmap,
        'create_comparison_image': create_comparison_image,
        'create_report_charts': create_report_charts,
    }


# =============================================================================
# EXPORTS
# =============================================================================

__all__ = [
    # Feature Extractors
    'FeatureExtractor',
    'ColorFeatureExtractor',
    'TextureFeatureExtractor',
    'NoiseFeatureExtractor',
    'FrequencyFeatureExtractor',
    'EdgeFeatureExtractor',
    'StatisticalFeatureExtractor',
    'extract_all_features',
    'extract_color_features',
    'extract_texture_features',
    'extract_noise_features',
    
    # File Handlers
    'FileHandler',
    'ImageHandler',
    'VideoHandler',
    'validate_file',
    'validate_image',
    'validate_video',
    'generate_thumbnail',
    'get_image_metadata',
    'get_video_metadata',
    'save_uploaded_file',
    'cleanup_temp_files',
    
    # Visualizations
    'Visualizer',
    'ELAVisualizer',
    'NoiseVisualizer',
    'FrequencyVisualizer',
    'HeatmapVisualizer',
    'create_ela_visualization',
    'create_noise_map',
    'create_frequency_spectrum',
    'create_analysis_heatmap',
    'create_comparison_image',
    'create_report_charts',
]


# =============================================================================
# DYNAMIC ATTRIBUTE ACCESS
# =============================================================================

_feature_extractors_cache = None
_file_handlers_cache = None
_visualizations_cache = None


def __getattr__(name):
    """
    Lazy loading of module attributes.
    This allows importing specific classes/functions without loading all modules.
    """
    global _feature_extractors_cache, _file_handlers_cache, _visualizations_cache
    
    # Check feature extractors
    feature_extractor_names = [
        'FeatureExtractor', 'ColorFeatureExtractor', 'TextureFeatureExtractor',
        'NoiseFeatureExtractor', 'FrequencyFeatureExtractor', 'EdgeFeatureExtractor',
        'StatisticalFeatureExtractor', 'extract_all_features', 'extract_color_features',
        'extract_texture_features', 'extract_noise_features',
    ]
    if name in feature_extractor_names:
        if _feature_extractors_cache is None:
            _feature_extractors_cache = _import_feature_extractors()
        return _feature_extractors_cache[name]
    
    # Check file handlers
    file_handler_names = [
        'FileHandler', 'ImageHandler', 'VideoHandler', 'validate_file',
        'validate_image', 'validate_video', 'generate_thumbnail',
        'get_image_metadata', 'get_video_metadata', 'save_uploaded_file',
        'cleanup_temp_files',
    ]
    if name in file_handler_names:
        if _file_handlers_cache is None:
            _file_handlers_cache = _import_file_handlers()
        return _file_handlers_cache[name]
    
    # Check visualizations
    visualization_names = [
        'Visualizer', 'ELAVisualizer', 'NoiseVisualizer', 'FrequencyVisualizer',
        'HeatmapVisualizer', 'create_ela_visualization', 'create_noise_map',
        'create_frequency_spectrum', 'create_analysis_heatmap',
        'create_comparison_image', 'create_report_charts',
    ]
    if name in visualization_names:
        if _visualizations_cache is None:
            _visualizations_cache = _import_visualizations()
        return _visualizations_cache[name]
    
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_utils_info():
    """
    Get information about available utilities.
    
    Returns:
        dict: Information about utility modules
    """
    return {
        'version': __version__,
        'modules': {
            'feature_extractors': 'Extract features from images/videos',
            'file_handlers': 'Handle file uploads and processing',
            'visualizations': 'Generate analysis visualizations',
        },
        'feature_types': [
            'color', 'texture', 'noise', 'frequency', 'edge', 'statistical'
        ],
        'supported_formats': {
            'images': ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff'],
            'videos': ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'],
        },
    }


# Initialize logging
logger.info(f"Detection Utils Package v{__version__} initialized")