"""
Feature Extractors Module
=========================

This module provides comprehensive feature extraction utilities for
AI detection analysis. Features are extracted from images and videos
to be used in machine learning models and forensic analysis.

Feature Categories:
------------------
1. Color Features - Histograms, statistics, channel correlations
2. Texture Features - LBP, GLCM, Gabor filters
3. Noise Features - Noise patterns, variance, distribution
4. Frequency Features - FFT, DCT, wavelet analysis
5. Edge Features - Edge density, direction, coherence
6. Statistical Features - Image statistics, entropy, moments

Usage:
------
    from detection.utils.feature_extractors import FeatureExtractor
    
    extractor = FeatureExtractor()
    features = extractor.extract_all_features(image_path)
    
    # Or extract specific features
    color_features = extractor.extract_color_features(image)
    texture_features = extractor.extract_texture_features(image)

Author: AI Detection System
Version: 1.0.0
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import warnings

import numpy as np
import cv2
from PIL import Image
from scipy import ndimage, signal, stats, fftpack
from scipy.ndimage import generic_filter, uniform_filter
from skimage import feature, filters, measure, exposure
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor
import pywt

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ColorFeatures:
    """Container for color-based features"""
    histogram_r: np.ndarray = None
    histogram_g: np.ndarray = None
    histogram_b: np.ndarray = None
    mean_rgb: Tuple[float, float, float] = None
    std_rgb: Tuple[float, float, float] = None
    skewness_rgb: Tuple[float, float, float] = None
    kurtosis_rgb: Tuple[float, float, float] = None
    correlation_rg: float = 0.0
    correlation_rb: float = 0.0
    correlation_gb: float = 0.0
    dominant_colors: List[Tuple[int, int, int]] = None
    color_entropy: float = 0.0
    saturation_mean: float = 0.0
    saturation_std: float = 0.0
    value_mean: float = 0.0
    value_std: float = 0.0


@dataclass
class TextureFeatures:
    """Container for texture-based features"""
    lbp_histogram: np.ndarray = None
    lbp_entropy: float = 0.0
    lbp_uniformity: float = 0.0
    glcm_contrast: float = 0.0
    glcm_dissimilarity: float = 0.0
    glcm_homogeneity: float = 0.0
    glcm_energy: float = 0.0
    glcm_correlation: float = 0.0
    glcm_asm: float = 0.0
    gabor_mean: List[float] = None
    gabor_std: List[float] = None
    gabor_energy: List[float] = None


@dataclass
class NoiseFeatures:
    """Container for noise-based features"""
    noise_mean: float = 0.0
    noise_std: float = 0.0
    noise_variance: float = 0.0
    noise_skewness: float = 0.0
    noise_kurtosis: float = 0.0
    noise_entropy: float = 0.0
    noise_uniformity: float = 0.0
    horizontal_noise: float = 0.0
    vertical_noise: float = 0.0
    diagonal_noise: float = 0.0
    noise_distribution: str = ""
    gaussian_fit_score: float = 0.0
    snr: float = 0.0


@dataclass
class FrequencyFeatures:
    """Container for frequency-based features"""
    low_freq_energy: float = 0.0
    mid_freq_energy: float = 0.0
    high_freq_energy: float = 0.0
    freq_ratio_low_high: float = 0.0
    spectral_centroid: float = 0.0
    spectral_spread: float = 0.0
    spectral_rolloff: float = 0.0
    spectral_flatness: float = 0.0
    dct_energy_ratio: float = 0.0
    wavelet_energies: List[float] = None
    frequency_falloff_slope: float = 0.0
    frequency_falloff_r2: float = 0.0


@dataclass
class EdgeFeatures:
    """Container for edge-based features"""
    edge_density: float = 0.0
    edge_mean_magnitude: float = 0.0
    edge_std_magnitude: float = 0.0
    edge_direction_entropy: float = 0.0
    edge_coherence: float = 0.0
    canny_edge_ratio: float = 0.0
    sobel_magnitude_mean: float = 0.0
    laplacian_variance: float = 0.0
    gradient_orientation_hist: np.ndarray = None


@dataclass
class StatisticalFeatures:
    """Container for statistical features"""
    mean: float = 0.0
    std: float = 0.0
    variance: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    entropy: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0
    range_val: float = 0.0
    percentile_25: float = 0.0
    percentile_50: float = 0.0
    percentile_75: float = 0.0
    iqr: float = 0.0
    coefficient_of_variation: float = 0.0


@dataclass
class AllFeatures:
    """Container for all extracted features"""
    color: ColorFeatures = None
    texture: TextureFeatures = None
    noise: NoiseFeatures = None
    frequency: FrequencyFeatures = None
    edge: EdgeFeatures = None
    statistical: StatisticalFeatures = None
    image_size: Tuple[int, int] = None
    aspect_ratio: float = 0.0
    file_size: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert all features to dictionary"""
        result = {}
        
        for field_name in ['color', 'texture', 'noise', 'frequency', 'edge', 'statistical']:
            field_value = getattr(self, field_name)
            if field_value is not None:
                field_dict = {}
                for attr in dir(field_value):
                    if not attr.startswith('_'):
                        val = getattr(field_value, attr)
                        if isinstance(val, np.ndarray):
                            field_dict[attr] = val.tolist()
                        elif val is not None:
                            field_dict[attr] = val
                result[field_name] = field_dict
        
        result['image_size'] = self.image_size
        result['aspect_ratio'] = self.aspect_ratio
        result['file_size'] = self.file_size
        
        return result
    
    def to_vector(self) -> np.ndarray:
        """Convert features to flat numpy array for ML models"""
        vector = []
        
        # Add numerical features
        for field_name in ['color', 'texture', 'noise', 'frequency', 'edge', 'statistical']:
            field_value = getattr(self, field_name)
            if field_value is not None:
                for attr in dir(field_value):
                    if not attr.startswith('_'):
                        val = getattr(field_value, attr)
                        if isinstance(val, (int, float)):
                            vector.append(val)
                        elif isinstance(val, np.ndarray):
                            vector.extend(val.flatten()[:20])  # Limit array size
                        elif isinstance(val, (list, tuple)):
                            if all(isinstance(x, (int, float)) for x in val):
                                vector.extend(val[:10])
        
        vector.append(self.aspect_ratio)
        
        return np.array(vector, dtype=np.float32)


# =============================================================================
# BASE FEATURE EXTRACTOR
# =============================================================================

class BaseFeatureExtractor(ABC):
    """Abstract base class for feature extractors"""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def extract(self, image: np.ndarray) -> Any:
        """Extract features from image"""
        pass
    
    def _validate_image(self, image: np.ndarray) -> np.ndarray:
        """Validate and preprocess image"""
        if image is None:
            raise ValueError("Image is None")
        
        if len(image.shape) == 2:
            # Grayscale image
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        if len(image.shape) != 3:
            raise ValueError(f"Invalid image shape: {image.shape}")
        
        return image
    
    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image


# =============================================================================
# COLOR FEATURE EXTRACTOR
# =============================================================================

class ColorFeatureExtractor(BaseFeatureExtractor):
    """
    Extract color-based features from images.
    
    Features include:
    - Color histograms (RGB, HSV)
    - Color statistics (mean, std, skewness, kurtosis)
    - Channel correlations
    - Dominant colors
    - Color entropy
    """
    
    def __init__(self, n_bins: int = 256, n_dominant_colors: int = 5):
        super().__init__()
        self.n_bins = n_bins
        self.n_dominant_colors = n_dominant_colors
    
    def extract(self, image: np.ndarray) -> ColorFeatures:
        """
        Extract color features from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            ColorFeatures object containing all color features
        """
        image = self._validate_image(image)
        features = ColorFeatures()
        
        try:
            # Split channels
            b, g, r = cv2.split(image)
            
            # Calculate histograms
            features.histogram_r = cv2.calcHist([r], [0], None, [self.n_bins], [0, 256]).flatten()
            features.histogram_g = cv2.calcHist([g], [0], None, [self.n_bins], [0, 256]).flatten()
            features.histogram_b = cv2.calcHist([b], [0], None, [self.n_bins], [0, 256]).flatten()
            
            # Normalize histograms
            features.histogram_r = features.histogram_r / features.histogram_r.sum()
            features.histogram_g = features.histogram_g / features.histogram_g.sum()
            features.histogram_b = features.histogram_b / features.histogram_b.sum()
            
            # Calculate statistics for each channel
            features.mean_rgb = (float(np.mean(r)), float(np.mean(g)), float(np.mean(b)))
            features.std_rgb = (float(np.std(r)), float(np.std(g)), float(np.std(b)))
            features.skewness_rgb = (
                float(stats.skew(r.flatten())),
                float(stats.skew(g.flatten())),
                float(stats.skew(b.flatten()))
            )
            features.kurtosis_rgb = (
                float(stats.kurtosis(r.flatten())),
                float(stats.kurtosis(g.flatten())),
                float(stats.kurtosis(b.flatten()))
            )
            
            # Calculate channel correlations
            r_flat = r.flatten().astype(np.float64)
            g_flat = g.flatten().astype(np.float64)
            b_flat = b.flatten().astype(np.float64)
            
            sample_size = min(10000, len(r_flat))
            indices = np.random.choice(len(r_flat), sample_size, replace=False)
            
            features.correlation_rg = float(np.corrcoef(r_flat[indices], g_flat[indices])[0, 1])
            features.correlation_rb = float(np.corrcoef(r_flat[indices], b_flat[indices])[0, 1])
            features.correlation_gb = float(np.corrcoef(g_flat[indices], b_flat[indices])[0, 1])
            
            # Extract dominant colors using k-means
            features.dominant_colors = self._extract_dominant_colors(image)
            
            # Calculate color entropy
            features.color_entropy = self._calculate_color_entropy(features.histogram_r)
            
            # HSV analysis
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            
            features.saturation_mean = float(np.mean(s))
            features.saturation_std = float(np.std(s))
            features.value_mean = float(np.mean(v))
            features.value_std = float(np.std(v))
            
        except Exception as e:
            self.logger.error(f"Error extracting color features: {e}")
        
        return features
    
    def _extract_dominant_colors(self, image: np.ndarray) -> List[Tuple[int, int, int]]:
        """Extract dominant colors using k-means clustering"""
        try:
            # Reshape image
            pixels = image.reshape(-1, 3).astype(np.float32)
            
            # Sample pixels for efficiency
            sample_size = min(10000, len(pixels))
            indices = np.random.choice(len(pixels), sample_size, replace=False)
            sample = pixels[indices]
            
            # K-means clustering
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
            _, labels, centers = cv2.kmeans(
                sample, self.n_dominant_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
            )
            
            # Convert to integer RGB tuples
            dominant_colors = []
            for center in centers:
                # Convert BGR to RGB
                color = tuple(int(c) for c in center[::-1])
                dominant_colors.append(color)
            
            return dominant_colors
            
        except Exception as e:
            self.logger.warning(f"Error extracting dominant colors: {e}")
            return []
    
    def _calculate_color_entropy(self, histogram: np.ndarray) -> float:
        """Calculate entropy of color distribution"""
        # Remove zeros
        hist = histogram[histogram > 0]
        if len(hist) == 0:
            return 0.0
        
        # Calculate entropy
        entropy = -np.sum(hist * np.log2(hist))
        return float(entropy)


# =============================================================================
# TEXTURE FEATURE EXTRACTOR
# =============================================================================

class TextureFeatureExtractor(BaseFeatureExtractor):
    """
    Extract texture-based features from images.
    
    Features include:
    - Local Binary Patterns (LBP)
    - Gray Level Co-occurrence Matrix (GLCM)
    - Gabor filter responses
    """
    
    def __init__(
        self,
        lbp_radius: int = 3,
        lbp_n_points: int = 24,
        glcm_distances: List[int] = None,
        glcm_angles: List[float] = None,
        gabor_frequencies: List[float] = None,
        gabor_thetas: List[float] = None
    ):
        super().__init__()
        self.lbp_radius = lbp_radius
        self.lbp_n_points = lbp_n_points
        self.glcm_distances = glcm_distances or [1, 2, 3]
        self.glcm_angles = glcm_angles or [0, np.pi/4, np.pi/2, 3*np.pi/4]
        self.gabor_frequencies = gabor_frequencies or [0.1, 0.2, 0.3, 0.4]
        self.gabor_thetas = gabor_thetas or [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    def extract(self, image: np.ndarray) -> TextureFeatures:
        """
        Extract texture features from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            TextureFeatures object containing all texture features
        """
        image = self._validate_image(image)
        gray = self._to_grayscale(image)
        features = TextureFeatures()
        
        try:
            # LBP features
            lbp_features = self._extract_lbp_features(gray)
            features.lbp_histogram = lbp_features['histogram']
            features.lbp_entropy = lbp_features['entropy']
            features.lbp_uniformity = lbp_features['uniformity']
            
            # GLCM features
            glcm_features = self._extract_glcm_features(gray)
            features.glcm_contrast = glcm_features['contrast']
            features.glcm_dissimilarity = glcm_features['dissimilarity']
            features.glcm_homogeneity = glcm_features['homogeneity']
            features.glcm_energy = glcm_features['energy']
            features.glcm_correlation = glcm_features['correlation']
            features.glcm_asm = glcm_features['asm']
            
            # Gabor features
            gabor_features = self._extract_gabor_features(gray)
            features.gabor_mean = gabor_features['mean']
            features.gabor_std = gabor_features['std']
            features.gabor_energy = gabor_features['energy']
            
        except Exception as e:
            self.logger.error(f"Error extracting texture features: {e}")
        
        return features
    
    def _extract_lbp_features(self, gray: np.ndarray) -> Dict[str, Any]:
        """Extract Local Binary Pattern features"""
        # Calculate LBP
        lbp = local_binary_pattern(
            gray, self.lbp_n_points, self.lbp_radius, method='uniform'
        )
        
        # Calculate histogram
        n_bins = self.lbp_n_points + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        hist = hist.astype(np.float32) / hist.sum()
        
        # Calculate entropy
        hist_nonzero = hist[hist > 0]
        entropy = -np.sum(hist_nonzero * np.log2(hist_nonzero))
        
        # Calculate uniformity (ratio of uniform patterns)
        uniformity = hist[-1] if len(hist) > 0 else 0.0
        
        return {
            'histogram': hist,
            'entropy': float(entropy),
            'uniformity': float(uniformity),
        }
    
    def _extract_glcm_features(self, gray: np.ndarray) -> Dict[str, float]:
        """Extract Gray Level Co-occurrence Matrix features"""
        # Quantize to reduce levels
        gray_quantized = (gray // 16).astype(np.uint8)
        
        # Calculate GLCM
        glcm = graycomatrix(
            gray_quantized,
            distances=self.glcm_distances,
            angles=self.glcm_angles,
            levels=16,
            symmetric=True,
            normed=True
        )
        
        # Calculate properties
        contrast = np.mean(graycoprops(glcm, 'contrast'))
        dissimilarity = np.mean(graycoprops(glcm, 'dissimilarity'))
        homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
        energy = np.mean(graycoprops(glcm, 'energy'))
        correlation = np.mean(graycoprops(glcm, 'correlation'))
        asm = np.mean(graycoprops(glcm, 'ASM'))
        
        return {
            'contrast': float(contrast),
            'dissimilarity': float(dissimilarity),
            'homogeneity': float(homogeneity),
            'energy': float(energy),
            'correlation': float(correlation),
            'asm': float(asm),
        }
    
    def _extract_gabor_features(self, gray: np.ndarray) -> Dict[str, List[float]]:
        """Extract Gabor filter response features"""
        gray_float = gray.astype(np.float32) / 255.0
        
        means = []
        stds = []
        energies = []
        
        for freq in self.gabor_frequencies:
            for theta in self.gabor_thetas:
                try:
                    # Apply Gabor filter
                    filt_real, filt_imag = gabor(gray_float, frequency=freq, theta=theta)
                    
                    # Calculate response magnitude
                    magnitude = np.sqrt(filt_real**2 + filt_imag**2)
                    
                    means.append(float(np.mean(magnitude)))
                    stds.append(float(np.std(magnitude)))
                    energies.append(float(np.sum(magnitude**2)))
                    
                except Exception:
                    means.append(0.0)
                    stds.append(0.0)
                    energies.append(0.0)
        
        return {
            'mean': means,
            'std': stds,
            'energy': energies,
        }


# =============================================================================
# NOISE FEATURE EXTRACTOR
# =============================================================================

class NoiseFeatureExtractor(BaseFeatureExtractor):
    """
    Extract noise-based features from images.
    
    Features include:
    - Noise statistics (mean, variance, std)
    - Noise distribution analysis
    - Wavelet-based noise extraction
    - Signal-to-noise ratio
    """
    
    def __init__(self, wavelet: str = 'haar'):
        super().__init__()
        self.wavelet = wavelet
    
    def extract(self, image: np.ndarray) -> NoiseFeatures:
        """
        Extract noise features from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            NoiseFeatures object containing all noise features
        """
        image = self._validate_image(image)
        gray = self._to_grayscale(image).astype(np.float32)
        features = NoiseFeatures()
        
        try:
            # Extract noise using wavelet decomposition
            noise_components = self._extract_noise_wavelet(gray)
            
            # Combine noise components
            noise = np.concatenate([
                noise_components['horizontal'].flatten(),
                noise_components['vertical'].flatten(),
                noise_components['diagonal'].flatten()
            ])
            
            # Calculate noise statistics
            features.noise_mean = float(np.mean(noise))
            features.noise_std = float(np.std(noise))
            features.noise_variance = float(np.var(noise))
            features.noise_skewness = float(stats.skew(noise))
            features.noise_kurtosis = float(stats.kurtosis(noise))
            
            # Noise entropy
            hist, _ = np.histogram(noise, bins=50, density=True)
            hist = hist[hist > 0]
            features.noise_entropy = float(-np.sum(hist * np.log2(hist + 1e-10)))
            
            # Directional noise
            features.horizontal_noise = float(np.std(noise_components['horizontal']))
            features.vertical_noise = float(np.std(noise_components['vertical']))
            features.diagonal_noise = float(np.std(noise_components['diagonal']))
            
            # Noise uniformity
            total_noise = features.horizontal_noise + features.vertical_noise + features.diagonal_noise
            if total_noise > 0:
                ratios = [
                    features.horizontal_noise / total_noise,
                    features.vertical_noise / total_noise,
                    features.diagonal_noise / total_noise
                ]
                features.noise_uniformity = float(1.0 - np.std(ratios) * 3)
            
            # Test for Gaussian distribution
            if len(noise) > 100:
                sample = np.random.choice(noise, min(5000, len(noise)), replace=False)
                _, p_value = stats.normaltest(sample)
                features.gaussian_fit_score = float(p_value)
                features.noise_distribution = 'gaussian' if p_value > 0.05 else 'non-gaussian'
            
            # Signal-to-noise ratio
            signal = gray - self._extract_noise_median(gray)
            signal_power = np.mean(signal**2)
            noise_power = np.mean(np.array(noise)**2) + 1e-10
            features.snr = float(10 * np.log10(signal_power / noise_power))
            
        except Exception as e:
            self.logger.error(f"Error extracting noise features: {e}")
        
        return features
    
    def _extract_noise_wavelet(self, gray: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract noise using wavelet decomposition"""
        # Perform wavelet decomposition
        coeffs = pywt.dwt2(gray, self.wavelet)
        cA, (cH, cV, cD) = coeffs
        
        return {
            'horizontal': cH,
            'vertical': cV,
            'diagonal': cD,
            'approximation': cA,
        }
    
    def _extract_noise_median(self, gray: np.ndarray) -> np.ndarray:
        """Extract noise using median filter difference"""
        denoised = cv2.medianBlur(gray.astype(np.uint8), 5)
        noise = gray - denoised.astype(np.float32)
        return noise


# =============================================================================
# FREQUENCY FEATURE EXTRACTOR
# =============================================================================

class FrequencyFeatureExtractor(BaseFeatureExtractor):
    """
    Extract frequency-based features from images.
    
    Features include:
    - FFT analysis
    - DCT analysis
    - Wavelet analysis
    - Spectral features
    """
    
    def __init__(self, n_freq_bands: int = 4):
        super().__init__()
        self.n_freq_bands = n_freq_bands
    
    def extract(self, image: np.ndarray) -> FrequencyFeatures:
        """
        Extract frequency features from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            FrequencyFeatures object containing all frequency features
        """
        image = self._validate_image(image)
        gray = self._to_grayscale(image).astype(np.float32)
        features = FrequencyFeatures()
        
        try:
            # FFT analysis
            fft_features = self._extract_fft_features(gray)
            features.low_freq_energy = fft_features['low_energy']
            features.mid_freq_energy = fft_features['mid_energy']
            features.high_freq_energy = fft_features['high_energy']
            features.freq_ratio_low_high = fft_features['ratio_low_high']
            features.spectral_centroid = fft_features['centroid']
            features.spectral_spread = fft_features['spread']
            features.spectral_rolloff = fft_features['rolloff']
            features.spectral_flatness = fft_features['flatness']
            
            # DCT analysis
            dct_features = self._extract_dct_features(gray)
            features.dct_energy_ratio = dct_features['energy_ratio']
            
            # Wavelet analysis
            wavelet_features = self._extract_wavelet_features(gray)
            features.wavelet_energies = wavelet_features['energies']
            
            # Frequency falloff analysis
            falloff_features = self._analyze_frequency_falloff(gray)
            features.frequency_falloff_slope = falloff_features['slope']
            features.frequency_falloff_r2 = falloff_features['r2']
            
        except Exception as e:
            self.logger.error(f"Error extracting frequency features: {e}")
        
        return features
    
    def _extract_fft_features(self, gray: np.ndarray) -> Dict[str, float]:
        """Extract FFT-based features"""
        h, w = gray.shape
        
        # Apply FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        
        # Log transform for better visualization
        magnitude_log = 20 * np.log(magnitude + 1)
        
        # Create radial distance map
        center_y, center_x = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_r = np.sqrt(center_x**2 + center_y**2)
        
        # Define frequency bands
        band_edges = [0, max_r * 0.15, max_r * 0.5, max_r]
        
        # Calculate energy in each band
        low_mask = r < band_edges[1]
        mid_mask = (r >= band_edges[1]) & (r < band_edges[2])
        high_mask = r >= band_edges[2]
        
        total_energy = np.sum(magnitude**2)
        low_energy = np.sum(magnitude[low_mask]**2) / total_energy
        mid_energy = np.sum(magnitude[mid_mask]**2) / total_energy
        high_energy = np.sum(magnitude[high_mask]**2) / total_energy
        
        # Spectral centroid
        freqs = np.linspace(0, 1, len(magnitude.flatten()))
        magnitude_flat = magnitude.flatten()
        centroid = np.sum(freqs * magnitude_flat) / (np.sum(magnitude_flat) + 1e-10)
        
        # Spectral spread
        spread = np.sqrt(np.sum((freqs - centroid)**2 * magnitude_flat) / (np.sum(magnitude_flat) + 1e-10))
        
        # Spectral rolloff (frequency below which 85% of energy is contained)
        cumsum = np.cumsum(np.sort(magnitude_flat)[::-1])
        rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
        rolloff = rolloff_idx / len(magnitude_flat)
        
        # Spectral flatness
        geometric_mean = np.exp(np.mean(np.log(magnitude_flat + 1e-10)))
        arithmetic_mean = np.mean(magnitude_flat)
        flatness = geometric_mean / (arithmetic_mean + 1e-10)
        
        return {
            'low_energy': float(low_energy),
            'mid_energy': float(mid_energy),
            'high_energy': float(high_energy),
            'ratio_low_high': float(low_energy / (high_energy + 1e-10)),
            'centroid': float(centroid),
            'spread': float(spread),
            'rolloff': float(rolloff),
            'flatness': float(flatness),
        }
    
    def _extract_dct_features(self, gray: np.ndarray) -> Dict[str, float]:
        """Extract DCT-based features"""
        # Apply DCT
        dct = fftpack.dct(fftpack.dct(gray.T, norm='ortho').T, norm='ortho')
        
        h, w = dct.shape
        
        # Energy in low frequency (top-left quarter)
        low_freq = dct[:h//4, :w//4]
        high_freq = dct[h//4:, w//4:]
        
        low_energy = np.sum(np.abs(low_freq)**2)
        high_energy = np.sum(np.abs(high_freq)**2)
        total_energy = np.sum(np.abs(dct)**2)
        
        energy_ratio = low_energy / (total_energy + 1e-10)
        
        return {
            'energy_ratio': float(energy_ratio),
            'low_energy': float(low_energy / total_energy),
            'high_energy': float(high_energy / total_energy),
        }
    
    def _extract_wavelet_features(self, gray: np.ndarray) -> Dict[str, List[float]]:
        """Extract wavelet-based features"""
        energies = []
        
        # Multi-level wavelet decomposition
        for level in range(1, 5):
            try:
                coeffs = pywt.wavedec2(gray, 'haar', level=level)
                
                # Calculate energy at this level
                level_energy = 0
                for i, c in enumerate(coeffs):
                    if isinstance(c, tuple):
                        for sub_c in c:
                            level_energy += np.sum(sub_c**2)
                    else:
                        level_energy += np.sum(c**2)
                
                energies.append(float(level_energy))
                
            except Exception:
                energies.append(0.0)
        
        # Normalize energies
        total = sum(energies) + 1e-10
        energies = [e / total for e in energies]
        
        return {'energies': energies}
    
    def _analyze_frequency_falloff(self, gray: np.ndarray) -> Dict[str, float]:
        """Analyze 1/f frequency falloff"""
        # Compute radial average of power spectrum
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        psd = np.abs(fshift)**2
        
        h, w = psd.shape
        center_y, center_x = h // 2, w // 2
        
        # Calculate radial average
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - center_x)**2 + (y - center_y)**2).astype(int)
        max_r = min(center_x, center_y)
        
        radial_profile = np.zeros(max_r)
        for i in range(max_r):
            mask = r == i
            if np.any(mask):
                radial_profile[i] = np.mean(psd[mask])
        
        # Fit power law in log-log space
        valid_range = slice(1, max_r)  # Exclude DC component
        x_log = np.log(np.arange(1, max_r))
        y_log = np.log(radial_profile[valid_range] + 1e-10)
        
        # Filter out infinities
        valid = np.isfinite(x_log) & np.isfinite(y_log)
        if np.sum(valid) < 5:
            return {'slope': 0.0, 'r2': 0.0}
        
        try:
            slope, intercept = np.polyfit(x_log[valid], y_log[valid], 1)
            
            # Calculate R-squared
            y_pred = slope * x_log[valid] + intercept
            ss_res = np.sum((y_log[valid] - y_pred)**2)
            ss_tot = np.sum((y_log[valid] - np.mean(y_log[valid]))**2)
            r2 = 1 - (ss_res / (ss_tot + 1e-10))
            
            return {'slope': float(slope), 'r2': float(max(0, r2))}
            
        except Exception:
            return {'slope': 0.0, 'r2': 0.0}


# =============================================================================
# EDGE FEATURE EXTRACTOR
# =============================================================================

class EdgeFeatureExtractor(BaseFeatureExtractor):
    """
    Extract edge-based features from images.
    
    Features include:
    - Edge density
    - Edge direction distribution
    - Edge coherence
    - Gradient statistics
    """
    
    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        sobel_ksize: int = 3
    ):
        super().__init__()
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.sobel_ksize = sobel_ksize
    
    def extract(self, image: np.ndarray) -> EdgeFeatures:
        """
        Extract edge features from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            EdgeFeatures object containing all edge features
        """
        image = self._validate_image(image)
        gray = self._to_grayscale(image)
        features = EdgeFeatures()
        
        try:
            # Canny edge detection
            edges = cv2.Canny(gray, self.canny_low, self.canny_high)
            features.edge_density = float(np.sum(edges > 0) / edges.size)
            features.canny_edge_ratio = features.edge_density
            
            # Sobel gradients
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=self.sobel_ksize)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=self.sobel_ksize)
            
            # Gradient magnitude and direction
            magnitude = np.sqrt(sobelx**2 + sobely**2)
            direction = np.arctan2(sobely, sobelx)
            
            features.edge_mean_magnitude = float(np.mean(magnitude))
            features.edge_std_magnitude = float(np.std(magnitude))
            features.sobel_magnitude_mean = features.edge_mean_magnitude
            
            # Edge direction entropy
            direction_hist, _ = np.histogram(direction.flatten(), bins=36, range=(-np.pi, np.pi))
            direction_hist = direction_hist.astype(np.float32) / (direction_hist.sum() + 1e-10)
            features.gradient_orientation_hist = direction_hist
            
            direction_hist_nonzero = direction_hist[direction_hist > 0]
            features.edge_direction_entropy = float(-np.sum(direction_hist_nonzero * np.log2(direction_hist_nonzero)))
            
            # Edge coherence
            kernel = np.ones((3, 3), np.uint8)
            dilated = cv2.dilate(edges, kernel, iterations=1)
            features.edge_coherence = float(np.sum(dilated > 0) / (np.sum(edges > 0) + 1))
            
            # Laplacian variance
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            features.laplacian_variance = float(np.var(laplacian))
            
        except Exception as e:
            self.logger.error(f"Error extracting edge features: {e}")
        
        return features


# =============================================================================
# STATISTICAL FEATURE EXTRACTOR
# =============================================================================

class StatisticalFeatureExtractor(BaseFeatureExtractor):
    """
    Extract statistical features from images.
    
    Features include:
    - Basic statistics (mean, std, variance)
    - Higher-order statistics (skewness, kurtosis)
    - Entropy
    - Percentiles
    """
    
    def extract(self, image: np.ndarray) -> StatisticalFeatures:
        """
        Extract statistical features from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            StatisticalFeatures object containing all statistical features
        """
        image = self._validate_image(image)
        gray = self._to_grayscale(image).astype(np.float64)
        features = StatisticalFeatures()
        
        try:
            flat = gray.flatten()
            
            # Basic statistics
            features.mean = float(np.mean(flat))
            features.std = float(np.std(flat))
            features.variance = float(np.var(flat))
            features.min_val = float(np.min(flat))
            features.max_val = float(np.max(flat))
            features.range_val = features.max_val - features.min_val
            
            # Higher-order statistics
            features.skewness = float(stats.skew(flat))
            features.kurtosis = float(stats.kurtosis(flat))
            
            # Entropy
            hist, _ = np.histogram(flat, bins=256, range=(0, 256), density=True)
            hist = hist[hist > 0]
            features.entropy = float(-np.sum(hist * np.log2(hist)))
            
            # Percentiles
            features.percentile_25 = float(np.percentile(flat, 25))
            features.percentile_50 = float(np.percentile(flat, 50))
            features.percentile_75 = float(np.percentile(flat, 75))
            features.iqr = features.percentile_75 - features.percentile_25
            
            # Coefficient of variation
            features.coefficient_of_variation = float(features.std / (features.mean + 1e-10))
            
        except Exception as e:
            self.logger.error(f"Error extracting statistical features: {e}")
        
        return features


# =============================================================================
# MAIN FEATURE EXTRACTOR CLASS
# =============================================================================

class FeatureExtractor:
    """
    Main feature extractor class that combines all feature extractors.
    
    Usage:
        extractor = FeatureExtractor()
        features = extractor.extract_all_features(image_path)
        feature_vector = features.to_vector()
    """
    
    def __init__(self):
        self.color_extractor = ColorFeatureExtractor()
        self.texture_extractor = TextureFeatureExtractor()
        self.noise_extractor = NoiseFeatureExtractor()
        self.frequency_extractor = FrequencyFeatureExtractor()
        self.edge_extractor = EdgeFeatureExtractor()
        self.statistical_extractor = StatisticalFeatureExtractor()
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def extract_all_features(
        self,
        image_input: Union[str, Path, np.ndarray],
        include: List[str] = None
    ) -> AllFeatures:
        """
        Extract all features from image.
        
        Args:
            image_input: Image path or numpy array
            include: List of feature types to include (default: all)
                    Options: ['color', 'texture', 'noise', 'frequency', 'edge', 'statistical']
        
        Returns:
            AllFeatures object containing all extracted features
        """
        # Load image if path provided
        if isinstance(image_input, (str, Path)):
            image_path = Path(image_input)
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            image = cv2.imread(str(image_path))
            file_size = image_path.stat().st_size
        else:
            image = image_input
            file_size = 0
        
        if image is None:
            raise ValueError("Failed to load image")
        
        features = AllFeatures()
        features.image_size = (image.shape[1], image.shape[0])  # (width, height)
        features.aspect_ratio = image.shape[1] / image.shape[0]
        features.file_size = file_size
        
        # Default: extract all features
        if include is None:
            include = ['color', 'texture', 'noise', 'frequency', 'edge', 'statistical']
        
        # Extract requested features
        if 'color' in include:
            self.logger.debug("Extracting color features...")
            features.color = self.color_extractor.extract(image)
        
        if 'texture' in include:
            self.logger.debug("Extracting texture features...")
            features.texture = self.texture_extractor.extract(image)
        
        if 'noise' in include:
            self.logger.debug("Extracting noise features...")
            features.noise = self.noise_extractor.extract(image)
        
        if 'frequency' in include:
            self.logger.debug("Extracting frequency features...")
            features.frequency = self.frequency_extractor.extract(image)
        
        if 'edge' in include:
            self.logger.debug("Extracting edge features...")
            features.edge = self.edge_extractor.extract(image)
        
        if 'statistical' in include:
            self.logger.debug("Extracting statistical features...")
            features.statistical = self.statistical_extractor.extract(image)
        
        return features
    
    def extract_color_features(self, image: np.ndarray) -> ColorFeatures:
        """Extract only color features"""
        return self.color_extractor.extract(image)
    
    def extract_texture_features(self, image: np.ndarray) -> TextureFeatures:
        """Extract only texture features"""
        return self.texture_extractor.extract(image)
    
    def extract_noise_features(self, image: np.ndarray) -> NoiseFeatures:
        """Extract only noise features"""
        return self.noise_extractor.extract(image)
    
    def extract_frequency_features(self, image: np.ndarray) -> FrequencyFeatures:
        """Extract only frequency features"""
        return self.frequency_extractor.extract(image)
    
    def extract_edge_features(self, image: np.ndarray) -> EdgeFeatures:
        """Extract only edge features"""
        return self.edge_extractor.extract(image)
    
    def extract_statistical_features(self, image: np.ndarray) -> StatisticalFeatures:
        """Extract only statistical features"""
        return self.statistical_extractor.extract(image)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

# Create singleton instance
_feature_extractor = None


def get_feature_extractor() -> FeatureExtractor:
    """Get singleton instance of FeatureExtractor"""
    global _feature_extractor
    if _feature_extractor is None:
        _feature_extractor = FeatureExtractor()
    return _feature_extractor


def extract_all_features(
    image_input: Union[str, Path, np.ndarray],
    include: List[str] = None
) -> AllFeatures:
    """Convenience function to extract all features"""
    return get_feature_extractor().extract_all_features(image_input, include)


def extract_color_features(image: np.ndarray) -> ColorFeatures:
    """Convenience function to extract color features"""
    return get_feature_extractor().extract_color_features(image)


def extract_texture_features(image: np.ndarray) -> TextureFeatures:
    """Convenience function to extract texture features"""
    return get_feature_extractor().extract_texture_features(image)


def extract_noise_features(image: np.ndarray) -> NoiseFeatures:
    """Convenience function to extract noise features"""
    return get_feature_extractor().extract_noise_features(image)