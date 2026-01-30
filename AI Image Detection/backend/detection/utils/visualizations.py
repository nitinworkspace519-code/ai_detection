"""
Visualizations Module
=====================

This module provides visualization utilities for the AI Detection system.
Generates visual representations of analysis results for better understanding.

Visualizations Include:
----------------------
- Error Level Analysis (ELA) images
- Noise maps
- Frequency spectrum visualizations
- Heat maps for detection scores
- Comparison images
- Analysis report charts

Usage:
------
    from detection.utils.visualizations import Visualizer
    
    vis = Visualizer()
    
    # Create ELA visualization
    ela_image = vis.create_ela_visualization(image_path)
    
    # Create noise map
    noise_map = vis.create_noise_map(image_path)
    
    # Create analysis charts
    charts = vis.create_report_charts(analysis_results)

Author: AI Detection System
Version: 1.0.0
"""

import os
import io
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
import tempfile
import base64

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import fftpack
import pywt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

logger = logging.getLogger(__name__)


# =============================================================================
# COLOR MAPS AND CONSTANTS
# =============================================================================

# Color schemes for visualizations
COLOR_SCHEMES = {
    'ai_detection': {
        'high_risk': '#eb3349',
        'medium_risk': '#ffd200',
        'low_risk': '#38ef7d',
        'neutral': '#667eea',
        'background': '#0f0f1a',
        'text': '#ffffff',
    },
    'heatmap': {
        'low': (56, 239, 125),     # Green
        'medium': (255, 210, 0),   # Yellow
        'high': (235, 51, 73),     # Red
    },
    'ela': 'hot',
    'frequency': 'viridis',
    'noise': 'coolwarm',
}


# =============================================================================
# VISUALIZATION DATA CLASSES
# =============================================================================

@dataclass
class VisualizationResult:
    """Container for visualization result"""
    image: np.ndarray
    title: str
    description: str
    colorbar_label: Optional[str] = None
    annotations: List[Dict[str, Any]] = None
    
    def to_base64(self, format: str = 'PNG') -> str:
        """Convert image to base64 string"""
        pil_image = Image.fromarray(self.image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def save(self, path: Union[str, Path], format: str = None):
        """Save visualization to file"""
        path = Path(path)
        if format is None:
            format = path.suffix[1:].upper()
        
        pil_image = Image.fromarray(self.image)
        pil_image.save(str(path), format)


# =============================================================================
# ELA VISUALIZER
# =============================================================================

class ELAVisualizer:
    """
    Creates Error Level Analysis visualizations.
    
    ELA highlights differences between the original image and a recompressed version,
    which can reveal manipulated regions.
    """
    
    def __init__(
        self,
        quality: int = 90,
        scale_factor: int = 15,
        colormap: str = 'hot'
    ):
        self.quality = quality
        self.scale_factor = scale_factor
        self.colormap = colormap
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def create(
        self,
        image: Union[str, Path, np.ndarray],
        show_original: bool = True
    ) -> VisualizationResult:
        """
        Create ELA visualization.
        
        Args:
            image: Input image
            show_original: Whether to show original alongside ELA
        
        Returns:
            VisualizationResult containing ELA visualization
        """
        try:
            # Load image
            if isinstance(image, (str, Path)):
                cv_image = cv2.imread(str(image))
            else:
                cv_image = image
            
            if cv_image is None:
                raise ValueError("Failed to load image")
            
            # Create temporary file for recompression
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                tmp_path = tmp.name
            
            # Save at specified quality
            cv2.imwrite(tmp_path, cv_image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            
            # Load recompressed image
            recompressed = cv2.imread(tmp_path)
            os.unlink(tmp_path)
            
            # Calculate difference
            ela = cv2.absdiff(cv_image, recompressed)
            
            # Scale and enhance
            ela_enhanced = np.clip(ela * self.scale_factor, 0, 255).astype(np.uint8)
            
            # Convert to grayscale for colormapping
            ela_gray = cv2.cvtColor(ela_enhanced, cv2.COLOR_BGR2GRAY)
            
            # Apply colormap
            ela_colored = cv2.applyColorMap(ela_gray, cv2.COLORMAP_HOT)
            
            # Convert to RGB
            ela_rgb = cv2.cvtColor(ela_colored, cv2.COLOR_BGR2RGB)
            
            if show_original:
                # Create side-by-side comparison
                original_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                
                # Resize if needed
                h = max(original_rgb.shape[0], ela_rgb.shape[0])
                
                # Pad images to same height
                original_padded = self._pad_to_height(original_rgb, h)
                ela_padded = self._pad_to_height(ela_rgb, h)
                
                # Combine horizontally with separator
                separator = np.ones((h, 10, 3), dtype=np.uint8) * 50
                combined = np.hstack([original_padded, separator, ela_padded])
                
                result_image = combined
            else:
                result_image = ela_rgb
            
            # Add title
            result_image = self._add_title(result_image, "Error Level Analysis (ELA)")
            
            return VisualizationResult(
                image=result_image,
                title="Error Level Analysis",
                description=f"ELA with quality={self.quality}, scale={self.scale_factor}x. "
                           "Uniform colors suggest AI generation; varying colors suggest camera capture.",
                colorbar_label="Error Level"
            )
            
        except Exception as e:
            self.logger.error(f"Error creating ELA visualization: {e}")
            raise
    
    def _pad_to_height(self, image: np.ndarray, target_height: int) -> np.ndarray:
        """Pad image to target height"""
        h, w = image.shape[:2]
        if h == target_height:
            return image
        
        pad_top = (target_height - h) // 2
        pad_bottom = target_height - h - pad_top
        
        return cv2.copyMakeBorder(
            image, pad_top, pad_bottom, 0, 0,
            cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    
    def _add_title(self, image: np.ndarray, title: str) -> np.ndarray:
        """Add title to image"""
        # Create title bar
        title_height = 40
        h, w = image.shape[:2]
        
        title_bar = np.zeros((title_height, w, 3), dtype=np.uint8)
        title_bar[:] = (30, 30, 30)
        
        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(title, font, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (title_height + text_size[1]) // 2
        
        cv2.putText(title_bar, title, (text_x, text_y), font, 0.7, (255, 255, 255), 2)
        
        # Combine
        return np.vstack([title_bar, image])


# =============================================================================
# NOISE VISUALIZER
# =============================================================================

class NoiseVisualizer:
    """
    Creates noise pattern visualizations.
    
    Visualizes the noise distribution in an image, which can reveal
    AI-generated content (often has uniform noise).
    """
    
    def __init__(self, wavelet: str = 'haar', scale_factor: int = 10):
        self.wavelet = wavelet
        self.scale_factor = scale_factor
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def create(
        self,
        image: Union[str, Path, np.ndarray],
        show_components: bool = True
    ) -> VisualizationResult:
        """
        Create noise visualization.
        
        Args:
            image: Input image
            show_components: Whether to show individual noise components
        
        Returns:
            VisualizationResult containing noise visualization
        """
        try:
            # Load image
            if isinstance(image, (str, Path)):
                cv_image = cv2.imread(str(image))
            else:
                cv_image = image
            
            if cv_image is None:
                raise ValueError("Failed to load image")
            
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            
            # Wavelet decomposition
            coeffs = pywt.dwt2(gray, self.wavelet)
            cA, (cH, cV, cD) = coeffs
            
            if show_components:
                # Create visualization with all components
                h, w = gray.shape
                
                # Normalize each component
                cH_norm = self._normalize_component(cH)
                cV_norm = self._normalize_component(cV)
                cD_norm = self._normalize_component(cD)
                cA_norm = self._normalize_component(cA)
                
                # Create grid layout
                top_row = np.hstack([cA_norm, cH_norm])
                bottom_row = np.hstack([cV_norm, cD_norm])
                grid = np.vstack([top_row, bottom_row])
                
                # Apply colormap
                grid_colored = cv2.applyColorMap(grid, cv2.COLORMAP_COOLWARM)
                result_image = cv2.cvtColor(grid_colored, cv2.COLOR_BGR2RGB)
                
                # Add labels
                result_image = self._add_component_labels(result_image)
            else:
                # Combined noise visualization
                noise_combined = np.sqrt(cH**2 + cV**2 + cD**2)
                noise_norm = self._normalize_component(noise_combined)
                
                noise_colored = cv2.applyColorMap(noise_norm, cv2.COLORMAP_COOLWARM)
                result_image = cv2.cvtColor(noise_colored, cv2.COLOR_BGR2RGB)
            
            # Add title
            result_image = self._add_title(result_image, "Noise Pattern Analysis")
            
            return VisualizationResult(
                image=result_image,
                title="Noise Analysis",
                description="Wavelet-based noise decomposition. Uniform patterns suggest AI generation.",
                colorbar_label="Noise Level"
            )
            
        except Exception as e:
            self.logger.error(f"Error creating noise visualization: {e}")
            raise
    
    def _normalize_component(self, component: np.ndarray) -> np.ndarray:
        """Normalize component to 0-255 range"""
        component = np.abs(component)
        component = component * self.scale_factor
        component = np.clip(component, 0, 255)
        return component.astype(np.uint8)
    
    def _add_component_labels(self, image: np.ndarray) -> np.ndarray:
        """Add labels to component grid"""
        h, w = image.shape[:2]
        half_w = w // 2
        half_h = h // 2
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        labels = [
            ("Approximation", (10, 30)),
            ("Horizontal", (half_w + 10, 30)),
            ("Vertical", (10, half_h + 30)),
            ("Diagonal", (half_w + 10, half_h + 30)),
        ]
        
        for label, pos in labels:
            cv2.putText(image, label, pos, font, 0.5, (255, 255, 255), 1)
        
        return image
    
    def _add_title(self, image: np.ndarray, title: str) -> np.ndarray:
        """Add title to image"""
        title_height = 40
        h, w = image.shape[:2]
        
        title_bar = np.zeros((title_height, w, 3), dtype=np.uint8)
        title_bar[:] = (30, 30, 30)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(title, font, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (title_height + text_size[1]) // 2
        
        cv2.putText(title_bar, title, (text_x, text_y), font, 0.7, (255, 255, 255), 2)
        
        return np.vstack([title_bar, image])


# =============================================================================
# FREQUENCY VISUALIZER
# =============================================================================

class FrequencyVisualizer:
    """
    Creates frequency spectrum visualizations.
    
    Shows the frequency distribution of an image, which can reveal
    AI-generated content (often has different frequency characteristics).
    """
    
    def __init__(self, log_scale: bool = True, colormap: str = 'viridis'):
        self.log_scale = log_scale
        self.colormap = colormap
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def create(
        self,
        image: Union[str, Path, np.ndarray],
        show_original: bool = True
    ) -> VisualizationResult:
        """
        Create frequency spectrum visualization.
        
        Args:
            image: Input image
            show_original: Whether to show original alongside spectrum
        
        Returns:
            VisualizationResult containing frequency visualization
        """
        try:
            # Load image
            if isinstance(image, (str, Path)):
                cv_image = cv2.imread(str(image))
            else:
                cv_image = image
            
            if cv_image is None:
                raise ValueError("Failed to load image")
            
            # Convert to grayscale
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            
            # Apply FFT
            f = np.fft.fft2(gray)
            fshift = np.fft.fftshift(f)
            
            # Compute magnitude spectrum
            magnitude = np.abs(fshift)
            
            if self.log_scale:
                magnitude = 20 * np.log(magnitude + 1)
            
            # Normalize to 0-255
            magnitude = magnitude - magnitude.min()
            magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
            
            # Apply colormap
            if self.colormap == 'viridis':
                spectrum_colored = cv2.applyColorMap(magnitude, cv2.COLORMAP_VIRIDIS)
            elif self.colormap == 'jet':
                spectrum_colored = cv2.applyColorMap(magnitude, cv2.COLORMAP_JET)
            else:
                spectrum_colored = cv2.applyColorMap(magnitude, cv2.COLORMAP_VIRIDIS)
            
            spectrum_rgb = cv2.cvtColor(spectrum_colored, cv2.COLOR_BGR2RGB)
            
            if show_original:
                # Resize spectrum to match original
                spectrum_resized = cv2.resize(spectrum_rgb, (cv_image.shape[1], cv_image.shape[0]))
                
                # Convert original to RGB
                original_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                
                # Combine
                separator = np.ones((original_rgb.shape[0], 10, 3), dtype=np.uint8) * 50
                result_image = np.hstack([original_rgb, separator, spectrum_resized])
            else:
                result_image = spectrum_rgb
            
            # Add title
            result_image = self._add_title(result_image, "Frequency Spectrum Analysis")
            
            return VisualizationResult(
                image=result_image,
                title="Frequency Spectrum",
                description="FFT magnitude spectrum. AI images often show different frequency patterns.",
                colorbar_label="Magnitude (dB)" if self.log_scale else "Magnitude"
            )
            
        except Exception as e:
            self.logger.error(f"Error creating frequency visualization: {e}")
            raise
    
    def _add_title(self, image: np.ndarray, title: str) -> np.ndarray:
        """Add title to image"""
        title_height = 40
        h, w = image.shape[:2]
        
        title_bar = np.zeros((title_height, w, 3), dtype=np.uint8)
        title_bar[:] = (30, 30, 30)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(title, font, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (title_height + text_size[1]) // 2
        
        cv2.putText(title_bar, title, (text_x, text_y), font, 0.7, (255, 255, 255), 2)
        
        return np.vstack([title_bar, image])


# =============================================================================
# HEATMAP VISUALIZER
# =============================================================================

class HeatmapVisualizer:
    """
    Creates heatmap visualizations for detection scores.
    
    Generates spatial heatmaps showing which regions of an image
    are more likely to be AI-generated.
    """
    
    def __init__(
        self,
        block_size: int = 32,
        colormap: str = 'RdYlGn_r',  # Red = high risk, Green = low risk
        alpha: float = 0.5
    ):
        self.block_size = block_size
        self.colormap = colormap
        self.alpha = alpha
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def create(
        self,
        image: Union[str, Path, np.ndarray],
        scores: np.ndarray = None,
        overlay: bool = True
    ) -> VisualizationResult:
        """
        Create heatmap visualization.
        
        Args:
            image: Input image
            scores: 2D array of scores (0-1), or None to compute from image
            overlay: Whether to overlay on original image
        
        Returns:
            VisualizationResult containing heatmap
        """
        try:
            # Load image
            if isinstance(image, (str, Path)):
                cv_image = cv2.imread(str(image))
            else:
                cv_image = image
            
            if cv_image is None:
                raise ValueError("Failed to load image")
            
            h, w = cv_image.shape[:2]
            
            # Generate scores if not provided
            if scores is None:
                scores = self._compute_block_scores(cv_image)
            
            # Resize scores to image size
            scores_resized = cv2.resize(
                scores.astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR
            )
            
            # Create heatmap using matplotlib colormap
            cmap = plt.get_cmap(self.colormap)
            heatmap_rgba = cmap(scores_resized)
            heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
            
            if overlay:
                # Convert original to RGB
                original_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                
                # Blend images
                result_image = cv2.addWeighted(
                    original_rgb, 1 - self.alpha,
                    heatmap_rgb, self.alpha,
                    0
                )
            else:
                result_image = heatmap_rgb
            
            # Add colorbar
            result_image = self._add_colorbar(result_image, scores)
            
            # Add title
            result_image = self._add_title(result_image, "AI Detection Heatmap")
            
            return VisualizationResult(
                image=result_image,
                title="Detection Heatmap",
                description="Spatial heatmap of AI detection scores. Red = high AI probability.",
                colorbar_label="AI Probability"
            )
            
        except Exception as e:
            self.logger.error(f"Error creating heatmap visualization: {e}")
            raise
    
    def _compute_block_scores(self, image: np.ndarray) -> np.ndarray:
        """Compute AI probability scores for each block"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        
        blocks_h = h // self.block_size
        blocks_w = w // self.block_size
        
        scores = np.zeros((blocks_h, blocks_w))
        
        for i in range(blocks_h):
            for j in range(blocks_w):
                y1 = i * self.block_size
                y2 = y1 + self.block_size
                x1 = j * self.block_size
                x2 = x1 + self.block_size
                
                block = gray[y1:y2, x1:x2]
                
                # Simple scoring based on texture uniformity
                std = np.std(block)
                entropy = self._calculate_entropy(block)
                
                # Lower std and entropy suggest AI generation
                score = max(0, min(1, 1.0 - (std / 50.0) * 0.5 - (entropy / 8.0) * 0.5))
                scores[i, j] = score
        
        return scores
    
    def _calculate_entropy(self, block: np.ndarray) -> float:
        """Calculate entropy of a block"""
        hist, _ = np.histogram(block.flatten(), bins=256, range=(0, 256), density=True)
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist + 1e-10))
    
    def _add_colorbar(self, image: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Add colorbar to image"""
        h, w = image.shape[:2]
        
        # Create colorbar
        colorbar_width = 30
        colorbar_height = h
        
        # Create gradient
        gradient = np.linspace(1, 0, colorbar_height).reshape(-1, 1)
        gradient = np.tile(gradient, (1, colorbar_width))
        
        # Apply colormap
        cmap = plt.get_cmap(self.colormap)
        colorbar_rgba = cmap(gradient)
        colorbar_rgb = (colorbar_rgba[:, :, :3] * 255).astype(np.uint8)
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(colorbar_rgb, "1.0", (2, 20), font, 0.4, (255, 255, 255), 1)
        cv2.putText(colorbar_rgb, "0.5", (2, colorbar_height // 2), font, 0.4, (255, 255, 255), 1)
        cv2.putText(colorbar_rgb, "0.0", (2, colorbar_height - 10), font, 0.4, (255, 255, 255), 1)
        
        # Add separator
        separator = np.ones((h, 5, 3), dtype=np.uint8) * 50
        
        return np.hstack([image, separator, colorbar_rgb])
    
    def _add_title(self, image: np.ndarray, title: str) -> np.ndarray:
        """Add title to image"""
        title_height = 40
        h, w = image.shape[:2]
        
        title_bar = np.zeros((title_height, w, 3), dtype=np.uint8)
        title_bar[:] = (30, 30, 30)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(title, font, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (title_height + text_size[1]) // 2
        
        cv2.putText(title_bar, title, (text_x, text_y), font, 0.7, (255, 255, 255), 2)
        
        return np.vstack([title_bar, image])


# =============================================================================
# MAIN VISUALIZER CLASS
# =============================================================================

class Visualizer:
    """
    Main visualizer class that combines all visualization types.
    
    Usage:
        vis = Visualizer()
        
        ela = vis.create_ela_visualization(image_path)
        noise = vis.create_noise_map(image_path)
        charts = vis.create_report_charts(results)
    """
    
    def __init__(self):
        self.ela_visualizer = ELAVisualizer()
        self.noise_visualizer = NoiseVisualizer()
        self.frequency_visualizer = FrequencyVisualizer()
        self.heatmap_visualizer = HeatmapVisualizer()
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def create_ela_visualization(
        self,
        image: Union[str, Path, np.ndarray],
        **kwargs
    ) -> VisualizationResult:
        """Create ELA visualization"""
        return self.ela_visualizer.create(image, **kwargs)
    
    def create_noise_map(
        self,
        image: Union[str, Path, np.ndarray],
        **kwargs
    ) -> VisualizationResult:
        """Create noise map visualization"""
        return self.noise_visualizer.create(image, **kwargs)
    
    def create_frequency_spectrum(
        self,
        image: Union[str, Path, np.ndarray],
        **kwargs
    ) -> VisualizationResult:
        """Create frequency spectrum visualization"""
        return self.frequency_visualizer.create(image, **kwargs)
    
    def create_analysis_heatmap(
        self,
        image: Union[str, Path, np.ndarray],
        scores: np.ndarray = None,
        **kwargs
    ) -> VisualizationResult:
        """Create analysis heatmap"""
        return self.heatmap_visualizer.create(image, scores, **kwargs)
    
    def create_comparison_image(
        self,
        original: Union[str, Path, np.ndarray],
        visualizations: List[VisualizationResult],
        layout: str = 'grid'
    ) -> np.ndarray:
        """
        Create comparison image with multiple visualizations.
        
        Args:
            original: Original image
            visualizations: List of visualization results
            layout: 'grid' or 'horizontal'
        
        Returns:
            Combined image as numpy array
        """
        # Load original
        if isinstance(original, (str, Path)):
            orig_img = cv2.imread(str(original))
            orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        else:
            orig_img = original
        
        # Get images from visualizations
        images = [orig_img] + [v.image for v in visualizations]
        
        # Resize all to same dimensions
        target_h = min(img.shape[0] for img in images)
        target_w = min(img.shape[1] for img in images)
        
        resized = []
        for img in images:
            resized.append(cv2.resize(img, (target_w, target_h)))
        
        if layout == 'horizontal':
            separator = np.ones((target_h, 5, 3), dtype=np.uint8) * 50
            combined = resized[0]
            for img in resized[1:]:
                combined = np.hstack([combined, separator, img])
        else:
            # Grid layout
            n = len(resized)
            cols = int(np.ceil(np.sqrt(n)))
            rows = int(np.ceil(n / cols))
            
            # Pad to fill grid
            while len(resized) < rows * cols:
                resized.append(np.zeros_like(resized[0]))
            
            # Create grid
            grid_rows = []
            for i in range(rows):
                row_images = resized[i*cols:(i+1)*cols]
                separator = np.ones((target_h, 5, 3), dtype=np.uint8) * 50
                row = row_images[0]
                for img in row_images[1:]:
                    row = np.hstack([row, separator, img])
                grid_rows.append(row)
            
            # Stack rows
            separator_row = np.ones((5, grid_rows[0].shape[1], 3), dtype=np.uint8) * 50
            combined = grid_rows[0]
            for row in grid_rows[1:]:
                combined = np.vstack([combined, separator_row, row])
        
        return combined
    
    def create_report_charts(
        self,
        analysis_results: Dict[str, Any],
        figsize: Tuple[int, int] = (12, 8)
    ) -> np.ndarray:
        """
        Create analysis report charts.
        
        Args:
            analysis_results: Dictionary of analysis results
            figsize: Figure size
        
        Returns:
            Chart image as numpy array
        """
        try:
            fig, axes = plt.subplots(2, 2, figsize=figsize)
            fig.patch.set_facecolor('#1a1a2e')
            
            # Color scheme
            colors = ['#667eea', '#38ef7d', '#f45c43', '#ffd200', '#764ba2']
            
            # 1. Score breakdown (pie chart)
            ax1 = axes[0, 0]
            scores = analysis_results.get('individual_scores', {})
            if scores:
                labels = list(scores.keys())
                values = list(scores.values())
                
                ax1.pie(values, labels=labels, autopct='%1.1f%%', colors=colors[:len(values)])
                ax1.set_title('Analysis Score Breakdown', color='white', fontsize=12)
            ax1.set_facecolor('#1a1a2e')
            
            # 2. Confidence gauge
            ax2 = axes[0, 1]
            confidence = analysis_results.get('confidence_score', 0.5)
            
            # Create gauge
            theta = np.linspace(0, np.pi, 100)
            r = np.ones(100)
            
            ax2.plot(theta, r, 'gray', linewidth=20, alpha=0.3)
            
            # Filled portion
            fill_theta = np.linspace(0, confidence * np.pi, 50)
            color = '#38ef7d' if confidence < 0.5 else '#f45c43'
            ax2.plot(fill_theta, np.ones(50), color, linewidth=20)
            
            ax2.set_ylim(0, 1.5)
            ax2.set_xlim(-0.1, np.pi + 0.1)
            ax2.axis('off')
            ax2.set_title(f'AI Probability: {confidence:.1%}', color='white', fontsize=12)
            ax2.set_facecolor('#1a1a2e')
            
            # 3. Analysis scores bar chart
            ax3 = axes[1, 0]
            if scores:
                x = range(len(scores))
                bars = ax3.bar(x, values, color=colors[:len(values)])
                ax3.set_xticks(x)
                ax3.set_xticklabels(labels, rotation=45, ha='right', color='white')
                ax3.set_ylabel('Score', color='white')
                ax3.set_title('Individual Analysis Scores', color='white', fontsize=12)
                ax3.tick_params(colors='white')
                ax3.set_facecolor('#1a1a2e')
            
            # 4. Summary text
            ax4 = axes[1, 1]
            ax4.axis('off')
            ax4.set_facecolor('#1a1a2e')
            
            verdict = analysis_results.get('verdict', 'Unknown')
            is_ai = analysis_results.get('is_ai_generated', False)
            
            summary_text = f"""
            Verdict: {verdict.upper()}
            
            AI Generated: {'YES' if is_ai else 'NO'}
            
            Confidence: {confidence:.1%}
            
            Processing Time: {analysis_results.get('processing_time', 0):.2f}s
            """
            
            ax4.text(
                0.5, 0.5, summary_text,
                transform=ax4.transAxes,
                fontsize=12,
                verticalalignment='center',
                horizontalalignment='center',
                color='white',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='#2a2a4a', alpha=0.8)
            )
            ax4.set_title('Analysis Summary', color='white', fontsize=12)
            
            plt.tight_layout()
            
            # Convert to numpy array
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            
            buf = canvas.buffer_rgba()
            image = np.asarray(buf)
            
            plt.close(fig)
            
            # Convert RGBA to RGB
            return image[:, :, :3]
            
        except Exception as e:
            self.logger.error(f"Error creating report charts: {e}")
            raise


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_ela_visualization(
    image: Union[str, Path, np.ndarray],
    **kwargs
) -> VisualizationResult:
    """Create ELA visualization"""
    return ELAVisualizer().create(image, **kwargs)


def create_noise_map(
    image: Union[str, Path, np.ndarray],
    **kwargs
) -> VisualizationResult:
    """Create noise map"""
    return NoiseVisualizer().create(image, **kwargs)


def create_frequency_spectrum(
    image: Union[str, Path, np.ndarray],
    **kwargs
) -> VisualizationResult:
    """Create frequency spectrum"""
    return FrequencyVisualizer().create(image, **kwargs)


def create_analysis_heatmap(
    image: Union[str, Path, np.ndarray],
    scores: np.ndarray = None,
    **kwargs
) -> VisualizationResult:
    """Create analysis heatmap"""
    return HeatmapVisualizer().create(image, scores, **kwargs)


def create_comparison_image(
    original: Union[str, Path, np.ndarray],
    visualizations: List[VisualizationResult],
    **kwargs
) -> np.ndarray:
    """Create comparison image"""
    return Visualizer().create_comparison_image(original, visualizations, **kwargs)


def create_report_charts(
    analysis_results: Dict[str, Any],
    **kwargs
) -> np.ndarray:
    """Create report charts"""
    return Visualizer().create_report_charts(analysis_results, **kwargs)