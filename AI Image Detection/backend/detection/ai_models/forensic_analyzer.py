"""
Forensic Analyzer Module for AI Detection System
=================================================

This module provides comprehensive forensic analysis techniques to detect
AI-generated images and videos. It includes both traditional digital forensics
methods and specialized techniques for detecting AI-generated content.

Analysis Techniques Included:
-----------------------------
1. Error Level Analysis (ELA)
2. Noise Analysis (Variance, Pattern, Distribution)
3. JPEG Artifact Analysis
4. Double Compression Detection
5. Color Filter Array (CFA) Analysis
6. Copy-Move Forgery Detection
7. Chromatic Aberration Analysis
8. Frequency Domain Analysis (FFT, DCT)
9. Texture Analysis (LBP, GLCM)
10. Edge Coherence Analysis
11. Metadata Analysis
12. Statistical Analysis
13. Shadow/Lighting Consistency
14. Reflection Analysis
15. Perspective/Geometry Analysis

Key Features:
-------------
- Multiple analysis techniques for robust detection
- Weighted scoring system for combining results
- Detailed analysis reports with visualizations
- Support for both images and video frames
- Confidence scoring with explainability

Usage:
------
    from detection.ai_models.forensic_analyzer import ForensicAnalyzer
    
    analyzer = ForensicAnalyzer()
    result = analyzer.analyze('/path/to/image.jpg')
    
    print(f"AI Probability: {result['ai_probability']:.2%}")
    print(f"ELA Score: {result['ela_analysis']['score']:.2f}")

Author: AI Detection System
Version: 1.0.0
"""

import os
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import warnings

import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageChops
from scipy import ndimage, signal, stats, fftpack
from scipy.ndimage import generic_filter, uniform_filter
from skimage import feature, filters, measure, exposure, morphology
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor
import pywt

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES AND ENUMS
# =============================================================================

class AnalysisType(Enum):
    """Enumeration of available analysis types"""
    ELA = "error_level_analysis"
    NOISE = "noise_analysis"
    JPEG = "jpeg_artifact_analysis"
    CFA = "cfa_analysis"
    FREQUENCY = "frequency_analysis"
    TEXTURE = "texture_analysis"
    EDGE = "edge_analysis"
    METADATA = "metadata_analysis"
    STATISTICAL = "statistical_analysis"
    CHROMATIC = "chromatic_aberration_analysis"
    COPY_MOVE = "copy_move_detection"
    SHADOW = "shadow_analysis"
    COMPRESSION = "compression_analysis"


@dataclass
class AnalysisResult:
    """Data class for individual analysis results"""
    analysis_type: str
    score: float  # 0.0 to 1.0 (higher = more likely AI)
    confidence: float  # 0.0 to 1.0
    details: Dict[str, Any] = field(default_factory=dict)
    visualization: Optional[np.ndarray] = None
    interpretation: str = ""


@dataclass
class ForensicReport:
    """Data class for complete forensic analysis report"""
    file_path: str
    file_type: str
    ai_probability: float
    confidence_score: float
    verdict: str
    analysis_results: Dict[str, AnalysisResult] = field(default_factory=dict)
    combined_scores: Dict[str, float] = field(default_factory=dict)
    processing_time: float = 0.0
    recommendations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# =============================================================================
# FORENSIC ANALYZER CLASS
# =============================================================================

class ForensicAnalyzer:
    """
    Comprehensive forensic analyzer for detecting AI-generated content.
    
    This class provides multiple forensic analysis techniques to detect
    AI-generated images and videos. Each technique produces a score
    indicating the likelihood of AI generation.
    
    Attributes:
        analysis_weights (dict): Weights for combining analysis results
        ela_quality (int): JPEG quality for ELA analysis
        noise_threshold (float): Threshold for noise detection
        enable_visualization (bool): Whether to generate visualizations
    
    Example:
        >>> analyzer = ForensicAnalyzer()
        >>> result = analyzer.analyze('image.jpg')
        >>> print(f"AI Generated: {result.ai_probability > 0.5}")
    """
    
    def __init__(
        self,
        analysis_weights: Optional[Dict[str, float]] = None,
        ela_quality: int = 90,
        noise_threshold: float = 0.05,
        enable_visualization: bool = False
    ):
        """
        Initialize the ForensicAnalyzer.
        
        Args:
            analysis_weights: Custom weights for combining analysis results
            ela_quality: JPEG quality level for ELA (default: 90)
            noise_threshold: Threshold for noise detection (default: 0.05)
            enable_visualization: Generate visualization images (default: False)
        """
        self.ela_quality = ela_quality
        self.noise_threshold = noise_threshold
        self.enable_visualization = enable_visualization
        
        # Default weights for combining analysis results
        self.analysis_weights = analysis_weights or {
            AnalysisType.ELA.value: 0.15,
            AnalysisType.NOISE.value: 0.15,
            AnalysisType.JPEG.value: 0.10,
            AnalysisType.CFA.value: 0.08,
            AnalysisType.FREQUENCY.value: 0.12,
            AnalysisType.TEXTURE.value: 0.10,
            AnalysisType.EDGE.value: 0.10,
            AnalysisType.STATISTICAL.value: 0.08,
            AnalysisType.CHROMATIC.value: 0.05,
            AnalysisType.COMPRESSION.value: 0.07,
        }
        
        logger.info("ForensicAnalyzer initialized")
    
    def analyze(
        self,
        file_path: str,
        analysis_types: Optional[List[AnalysisType]] = None
    ) -> ForensicReport:
        """
        Perform comprehensive forensic analysis on an image.
        
        Args:
            file_path: Path to the image file
            analysis_types: List of specific analyses to perform (default: all)
        
        Returns:
            ForensicReport: Complete analysis report
        
        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file format is not supported
        
        Example:
            >>> analyzer = ForensicAnalyzer()
            >>> report = analyzer.analyze('suspicious.jpg')
            >>> print(f"Verdict: {report.verdict}")
        """
        start_time = time.time()
        
        # Validate file
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Load image
        try:
            image = cv2.imread(str(file_path))
            if image is None:
                raise ValueError(f"Cannot read image: {file_path}")
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_pil = Image.open(file_path).convert('RGB')
        except Exception as e:
            raise ValueError(f"Error loading image: {e}")
        
        # Determine which analyses to run
        if analysis_types is None:
            analysis_types = list(AnalysisType)
        
        # Run analyses
        analysis_results = {}
        warnings_list = []
        
        for analysis_type in analysis_types:
            try:
                result = self._run_analysis(
                    analysis_type, 
                    image, 
                    image_rgb, 
                    image_pil,
                    file_path
                )
                if result is not None:
                    analysis_results[analysis_type.value] = result
            except Exception as e:
                logger.warning(f"Analysis {analysis_type.value} failed: {e}")
                warnings_list.append(f"{analysis_type.value}: {str(e)}")
        
        # Combine results
        combined_scores = self._combine_results(analysis_results)
        ai_probability = combined_scores.get('weighted_average', 0.5)
        confidence = combined_scores.get('confidence', 0.5)
        
        # Determine verdict
        verdict = self._determine_verdict(ai_probability, confidence)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            ai_probability, 
            confidence, 
            analysis_results
        )
        
        # Create report
        processing_time = time.time() - start_time
        
        report = ForensicReport(
            file_path=str(file_path),
            file_type=file_path.suffix.lower(),
            ai_probability=ai_probability,
            confidence_score=confidence,
            verdict=verdict,
            analysis_results=analysis_results,
            combined_scores=combined_scores,
            processing_time=processing_time,
            recommendations=recommendations,
            warnings=warnings_list
        )
        
        logger.info(
            f"Forensic analysis complete: {file_path.name} - "
            f"AI Probability: {ai_probability:.2%} - {processing_time:.2f}s"
        )
        
        return report
    
    def _run_analysis(
        self,
        analysis_type: AnalysisType,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray,
        image_pil: Image.Image,
        file_path: Path
    ) -> Optional[AnalysisResult]:
        """
        Run a specific analysis type.
        
        Args:
            analysis_type: Type of analysis to perform
            image_bgr: Image in BGR format (OpenCV)
            image_rgb: Image in RGB format
            image_pil: Image as PIL Image
            file_path: Path to the original file
        
        Returns:
            AnalysisResult or None if analysis fails
        """
        analysis_map = {
            AnalysisType.ELA: self._ela_analysis,
            AnalysisType.NOISE: self._noise_analysis,
            AnalysisType.JPEG: self._jpeg_artifact_analysis,
            AnalysisType.CFA: self._cfa_analysis,
            AnalysisType.FREQUENCY: self._frequency_analysis,
            AnalysisType.TEXTURE: self._texture_analysis,
            AnalysisType.EDGE: self._edge_analysis,
            AnalysisType.METADATA: self._metadata_analysis,
            AnalysisType.STATISTICAL: self._statistical_analysis,
            AnalysisType.CHROMATIC: self._chromatic_aberration_analysis,
            AnalysisType.COPY_MOVE: self._copy_move_detection,
            AnalysisType.COMPRESSION: self._compression_analysis,
            AnalysisType.SHADOW: self._shadow_analysis,
        }
        
        analysis_func = analysis_map.get(analysis_type)
        if analysis_func is None:
            return None
        
        # Call the appropriate analysis function
        if analysis_type == AnalysisType.METADATA:
            return analysis_func(file_path, image_pil)
        else:
            return analysis_func(image_bgr, image_rgb)
    
    # =========================================================================
    # ERROR LEVEL ANALYSIS (ELA)
    # =========================================================================
    
    def _ela_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Perform Error Level Analysis (ELA).
        
        ELA works by resaving the image at a known quality level and comparing
        the difference. AI-generated images often show uniform error levels,
        while edited images show varying levels at manipulation boundaries.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with ELA findings
        """
        import tempfile
        
        # Save image at specified quality
        temp_path = tempfile.mktemp(suffix='.jpg')
        
        try:
            # Resave at specified quality
            cv2.imwrite(
                temp_path, 
                image_bgr, 
                [cv2.IMWRITE_JPEG_QUALITY, self.ela_quality]
            )
            
            # Load resaved image
            resaved = cv2.imread(temp_path)
            
            if resaved is None:
                raise ValueError("Failed to load resaved image")
            
            # Calculate difference
            ela_image = cv2.absdiff(image_bgr, resaved)
            
            # Enhance for visualization
            ela_enhanced = ela_image * 20  # Scale up differences
            ela_enhanced = np.clip(ela_enhanced, 0, 255).astype(np.uint8)
            
            # Calculate metrics
            ela_gray = cv2.cvtColor(ela_image, cv2.COLOR_BGR2GRAY)
            
            # Mean and standard deviation of error levels
            mean_error = float(np.mean(ela_gray))
            std_error = float(np.std(ela_gray))
            max_error = float(np.max(ela_gray))
            
            # Error level uniformity (AI images tend to have uniform errors)
            uniformity = 1.0 - (std_error / (mean_error + 1e-10))
            uniformity = max(0, min(1, uniformity))
            
            # Calculate regional variance
            h, w = ela_gray.shape
            regions = []
            region_size = 64
            
            for i in range(0, h - region_size, region_size):
                for j in range(0, w - region_size, region_size):
                    region = ela_gray[i:i+region_size, j:j+region_size]
                    regions.append(np.std(region))
            
            region_variance = np.var(regions) if regions else 0
            
            # Low regional variance suggests AI generation
            regional_uniformity = 1.0 - min(1.0, region_variance / 10.0)
            
            # Calculate score (higher = more likely AI)
            # AI images typically have low mean error and high uniformity
            score = 0.0
            
            if mean_error < 5:  # Very low error (unusual)
                score += 0.3
            elif mean_error < 10:
                score += 0.15
            
            if uniformity > 0.7:  # High uniformity (AI-like)
                score += 0.3
            elif uniformity > 0.5:
                score += 0.15
            
            if regional_uniformity > 0.8:
                score += 0.2
            elif regional_uniformity > 0.6:
                score += 0.1
            
            score = min(1.0, score)
            
            # Determine interpretation
            if score > 0.6:
                interpretation = "High ELA uniformity suggests possible AI generation"
            elif score > 0.4:
                interpretation = "Moderate ELA patterns - inconclusive"
            else:
                interpretation = "ELA patterns consistent with natural/camera image"
            
            return AnalysisResult(
                analysis_type=AnalysisType.ELA.value,
                score=score,
                confidence=min(0.9, 0.5 + abs(score - 0.5)),
                details={
                    'mean_error': mean_error,
                    'std_error': std_error,
                    'max_error': max_error,
                    'uniformity': uniformity,
                    'regional_uniformity': regional_uniformity,
                    'region_variance': float(region_variance),
                },
                visualization=ela_enhanced if self.enable_visualization else None,
                interpretation=interpretation
            )
            
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    # =========================================================================
    # NOISE ANALYSIS
    # =========================================================================
    
    def _noise_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze noise patterns in the image.
        
        AI-generated images often have uniform or synthetic-looking noise patterns,
        while real camera images have characteristic sensor noise.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with noise analysis findings
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Extract noise using wavelet decomposition
        coeffs = pywt.dwt2(gray, 'haar')
        cA, (cH, cV, cD) = coeffs
        
        # Combine detail coefficients (these capture noise)
        noise_horizontal = cH
        noise_vertical = cV
        noise_diagonal = cD
        
        # Calculate noise statistics
        h_std = float(np.std(noise_horizontal))
        v_std = float(np.std(noise_vertical))
        d_std = float(np.std(noise_diagonal))
        
        # Noise variance ratio between directions
        total_std = h_std + v_std + d_std
        h_ratio = h_std / (total_std + 1e-10)
        v_ratio = v_std / (total_std + 1e-10)
        d_ratio = d_std / (total_std + 1e-10)
        
        # Check for balanced noise (AI images often have very balanced noise)
        noise_balance = 1.0 - np.std([h_ratio, v_ratio, d_ratio]) * 10
        noise_balance = max(0, min(1, noise_balance))
        
        # Apply median filter to extract noise
        denoised = cv2.medianBlur(gray.astype(np.uint8), 5)
        noise_image = np.abs(gray - denoised.astype(np.float32))
        
        # Calculate noise uniformity across regions
        h, w = noise_image.shape
        block_size = 32
        regional_noise = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = noise_image[i:i+block_size, j:j+block_size]
                regional_noise.append(np.std(block))
        
        noise_consistency = 1.0 - (np.std(regional_noise) / (np.mean(regional_noise) + 1e-10))
        noise_consistency = max(0, min(1, noise_consistency))
        
        # Test for Gaussian distribution (natural noise is typically Gaussian)
        noise_flat = noise_image.flatten()
        sample_size = min(10000, len(noise_flat))
        sample = np.random.choice(noise_flat, sample_size, replace=False)
        
        try:
            _, p_value = stats.normaltest(sample)
        except:
            p_value = 0.5
        
        # Very high p-value suggests too-perfect Gaussian (synthetic)
        gaussian_score = float(min(1.0, p_value * 2))
        
        # Calculate overall score
        score = 0.0
        
        # High noise balance is suspicious
        if noise_balance > 0.85:
            score += 0.25
        elif noise_balance > 0.7:
            score += 0.1
        
        # High noise consistency is suspicious
        if noise_consistency > 0.9:
            score += 0.3
        elif noise_consistency > 0.75:
            score += 0.15
        
        # Very Gaussian noise is suspicious
        if gaussian_score > 0.7:
            score += 0.25
        elif gaussian_score > 0.5:
            score += 0.1
        
        score = min(1.0, score)
        
        # Interpretation
        if score > 0.6:
            interpretation = "Noise patterns suggest synthetic/AI generation"
        elif score > 0.4:
            interpretation = "Noise patterns are ambiguous"
        else:
            interpretation = "Noise patterns consistent with camera capture"
        
        return AnalysisResult(
            analysis_type=AnalysisType.NOISE.value,
            score=score,
            confidence=min(0.85, 0.5 + abs(score - 0.5)),
            details={
                'horizontal_noise': h_std,
                'vertical_noise': v_std,
                'diagonal_noise': d_std,
                'noise_balance': noise_balance,
                'noise_consistency': noise_consistency,
                'gaussian_score': gaussian_score,
                'mean_noise_level': float(np.mean(noise_image)),
            },
            visualization=None,
            interpretation=interpretation
        )
    
    # =========================================================================
    # JPEG ARTIFACT ANALYSIS
    # =========================================================================
    
    def _jpeg_artifact_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze JPEG compression artifacts.
        
        JPEG compression creates characteristic 8x8 block artifacts.
        AI-generated images may have inconsistent or absent JPEG artifacts.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with JPEG artifact findings
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        
        # Analyze 8x8 block boundaries
        block_size = 8
        boundary_diffs_h = []  # Horizontal boundaries
        boundary_diffs_v = []  # Vertical boundaries
        
        # Horizontal block boundaries
        for i in range(block_size, h, block_size):
            if i < h:
                diff = np.abs(gray[i-1, :] - gray[i, :])
                boundary_diffs_h.append(np.mean(diff))
        
        # Vertical block boundaries
        for j in range(block_size, w, block_size):
            if j < w:
                diff = np.abs(gray[:, j-1] - gray[:, j])
                boundary_diffs_v.append(np.mean(diff))
        
        mean_h_diff = float(np.mean(boundary_diffs_h)) if boundary_diffs_h else 0
        mean_v_diff = float(np.mean(boundary_diffs_v)) if boundary_diffs_v else 0
        
        # Compare block boundaries to non-boundary differences
        non_boundary_diffs = []
        for i in range(1, h-1):
            if i % block_size != 0:
                diff = np.abs(gray[i-1, :] - gray[i, :])
                non_boundary_diffs.append(np.mean(diff))
        
        mean_non_boundary = float(np.mean(non_boundary_diffs)) if non_boundary_diffs else 1
        
        # Block boundary strength (higher = more JPEG artifacts)
        boundary_strength = (mean_h_diff + mean_v_diff) / (2 * mean_non_boundary + 1e-10)
        
        # DCT coefficient analysis
        dct_grid_score = self._analyze_dct_grid(gray)
        
        # Quantization table estimation
        quantization_uniformity = self._estimate_quantization_uniformity(gray)
        
        # Calculate score
        # AI images may have either no JPEG artifacts (never compressed)
        # or inconsistent artifacts
        score = 0.0
        
        # Very low boundary strength suggests never JPEG compressed (suspicious)
        if boundary_strength < 0.8:
            score += 0.3
        elif boundary_strength < 1.0:
            score += 0.15
        
        # Check DCT grid consistency
        if dct_grid_score < 0.5:
            score += 0.25
        elif dct_grid_score < 0.7:
            score += 0.1
        
        # Check quantization uniformity
        if quantization_uniformity < 0.6:
            score += 0.25
        elif quantization_uniformity < 0.75:
            score += 0.1
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "JPEG artifacts absent or inconsistent - possible AI generation"
        elif score > 0.3:
            interpretation = "JPEG artifact patterns are ambiguous"
        else:
            interpretation = "JPEG artifacts consistent with standard compression"
        
        return AnalysisResult(
            analysis_type=AnalysisType.JPEG.value,
            score=score,
            confidence=min(0.8, 0.5 + abs(score - 0.5)),
            details={
                'boundary_strength': boundary_strength,
                'horizontal_boundary_diff': mean_h_diff,
                'vertical_boundary_diff': mean_v_diff,
                'dct_grid_score': dct_grid_score,
                'quantization_uniformity': quantization_uniformity,
            },
            visualization=None,
            interpretation=interpretation
        )
    
    def _analyze_dct_grid(self, gray: np.ndarray) -> float:
        """Analyze DCT coefficient patterns for JPEG artifacts"""
        h, w = gray.shape
        block_size = 8
        
        # Analyze DCT coefficients in blocks
        dct_patterns = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
                
                # Check if high-frequency components are quantized (zeros or multiples)
                hf_coeffs = dct_block[4:, 4:].flatten()
                zero_ratio = np.sum(np.abs(hf_coeffs) < 0.5) / len(hf_coeffs)
                dct_patterns.append(zero_ratio)
        
        # Consistent zero ratio across blocks suggests JPEG
        if dct_patterns:
            consistency = 1.0 - np.std(dct_patterns)
            return float(max(0, min(1, consistency)))
        return 0.5
    
    def _estimate_quantization_uniformity(self, gray: np.ndarray) -> float:
        """Estimate JPEG quantization table uniformity"""
        # Look for periodic patterns in DCT coefficients
        h, w = gray.shape
        
        # Apply DCT to entire image
        dct_full = fftpack.dct(fftpack.dct(gray.T, norm='ortho').T, norm='ortho')
        
        # Check for 8x8 periodicity in DCT domain
        magnitude = np.abs(dct_full)
        
        # Calculate autocorrelation at 8-pixel intervals
        autocorr_h = np.correlate(magnitude[0, :min(256, w)], magnitude[0, :min(256, w)], mode='full')
        autocorr_h = autocorr_h[len(autocorr_h)//2:]
        
        if len(autocorr_h) > 8:
            peak_ratio = autocorr_h[8] / (autocorr_h[0] + 1e-10)
            return float(min(1, max(0, peak_ratio)))
        
        return 0.5
    
    # =========================================================================
    # COLOR FILTER ARRAY (CFA) ANALYSIS
    # =========================================================================
    
    def _cfa_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze Color Filter Array (Bayer pattern) artifacts.
        
        Real camera images have demosaicing artifacts from the Bayer pattern.
        AI-generated images typically lack these patterns.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with CFA analysis findings
        """
        # Split color channels
        b, g, r = cv2.split(image_bgr)
        
        # Calculate inter-channel correlations
        r_flat, g_flat, b_flat = r.flatten(), g.flatten(), b.flatten()
        
        corr_rg = float(np.corrcoef(r_flat[:10000], g_flat[:10000])[0, 1])
        corr_rb = float(np.corrcoef(r_flat[:10000], b_flat[:10000])[0, 1])
        corr_gb = float(np.corrcoef(g_flat[:10000], b_flat[:10000])[0, 1])
        
        # Analyze demosaicing artifacts (checkerboard patterns)
        # Real cameras have specific demosaicing patterns
        demosaic_score = self._detect_demosaic_patterns(image_bgr)
        
        # Check for chromatic correlations at edges
        edges = cv2.Canny(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edge_pixels = np.where(edges > 0)
        
        if len(edge_pixels[0]) > 100:
            edge_r = r[edge_pixels]
            edge_g = g[edge_pixels]
            edge_b = b[edge_pixels]
            
            edge_corr_rg = float(np.corrcoef(edge_r[:1000], edge_g[:1000])[0, 1])
            edge_consistency = abs(edge_corr_rg - corr_rg)
        else:
            edge_consistency = 0.5
        
        # Calculate score
        # AI images typically have too-perfect color correlations
        mean_corr = (corr_rg + corr_rb + corr_gb) / 3
        
        score = 0.0
        
        # Very high correlations suggest AI
        if mean_corr > 0.95:
            score += 0.3
        elif mean_corr > 0.9:
            score += 0.15
        
        # Low demosaic score suggests AI (no camera artifacts)
        if demosaic_score < 0.3:
            score += 0.35
        elif demosaic_score < 0.5:
            score += 0.2
        
        # High edge consistency might suggest AI
        if edge_consistency < 0.05:
            score += 0.2
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Absence of camera CFA patterns suggests AI generation"
        elif score > 0.3:
            interpretation = "CFA patterns are ambiguous"
        else:
            interpretation = "CFA patterns consistent with camera capture"
        
        return AnalysisResult(
            analysis_type=AnalysisType.CFA.value,
            score=score,
            confidence=min(0.75, 0.5 + abs(score - 0.5)),
            details={
                'correlation_rg': corr_rg,
                'correlation_rb': corr_rb,
                'correlation_gb': corr_gb,
                'mean_correlation': mean_corr,
                'demosaic_score': demosaic_score,
                'edge_consistency': float(edge_consistency),
            },
            visualization=None,
            interpretation=interpretation
        )
    
    def _detect_demosaic_patterns(self, image_bgr: np.ndarray) -> float:
        """Detect camera demosaicing patterns"""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Look for 2x2 periodic patterns (Bayer pattern artifacts)
        # Apply FFT and look for peaks at specific frequencies
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # Check for peaks at half-Nyquist frequencies (demosaic artifacts)
        half_h, half_w = h // 4, w // 4
        
        # Sample regions where demosaic artifacts would appear
        artifact_region = magnitude[center_h-half_h:center_h+half_h, center_w-half_w:center_w+half_w]
        center_region = magnitude[center_h-10:center_h+10, center_w-10:center_w+10]
        
        # Ratio of artifact region to center
        artifact_strength = np.mean(artifact_region) / (np.mean(center_region) + 1e-10)
        
        return float(min(1, max(0, artifact_strength * 2)))
    
    # =========================================================================
    # FREQUENCY DOMAIN ANALYSIS
    # =========================================================================
    
    def _frequency_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze image in frequency domain using FFT and DCT.
        
        AI-generated images often have characteristic frequency patterns
        different from natural images.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with frequency analysis findings
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        
        # FFT Analysis
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        
        # Analyze frequency distribution
        center_h, center_w = h // 2, w // 2
        
        # Create radial frequency bands
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - center_w)**2 + (y - center_h)**2)
        
        # Divide into frequency bands
        bands = [
            (0, min(h, w) * 0.1),      # Low frequency
            (min(h, w) * 0.1, min(h, w) * 0.3),   # Mid-low
            (min(h, w) * 0.3, min(h, w) * 0.5),   # Mid-high
            (min(h, w) * 0.5, min(h, w))          # High frequency
        ]
        
        band_energies = []
        for low, high in bands:
            mask = (r >= low) & (r < high)
            energy = np.mean(magnitude_spectrum[mask])
            band_energies.append(float(energy))
        
        total_energy = sum(band_energies)
        band_ratios = [e / (total_energy + 1e-10) for e in band_energies]
        
        # Calculate frequency distribution metrics
        low_freq_ratio = band_ratios[0]
        high_freq_ratio = band_ratios[-1]
        
        # DCT Analysis
        dct_result = fftpack.dct(fftpack.dct(gray.T, norm='ortho').T, norm='ortho')
        dct_magnitude = np.abs(dct_result)
        
        # Analyze DCT energy concentration
        dct_low = np.sum(dct_magnitude[:h//4, :w//4])
        dct_high = np.sum(dct_magnitude[h//4:, w//4:])
        dct_ratio = dct_low / (dct_low + dct_high + 1e-10)
        
        # Check for unnatural frequency falloff
        # Natural images typically have 1/f frequency falloff
        radial_profile = self._calculate_radial_profile(magnitude_spectrum, center_h, center_w)
        falloff_linearity = self._analyze_frequency_falloff(radial_profile)
        
        # Calculate score
        score = 0.0
        
        # Unusual frequency distribution
        if high_freq_ratio < 0.05:  # Too little high frequency
            score += 0.25
        elif high_freq_ratio > 0.3:  # Too much high frequency (sharpening)
            score += 0.15
        
        # DCT concentration
        if dct_ratio > 0.95:  # Too smooth
            score += 0.2
        elif dct_ratio < 0.7:  # Unusual
            score += 0.1
        
        # Frequency falloff
        if falloff_linearity < 0.8:  # Deviates from natural 1/f
            score += 0.3
        elif falloff_linearity < 0.9:
            score += 0.15
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Frequency patterns suggest AI generation"
        elif score > 0.3:
            interpretation = "Frequency patterns are ambiguous"
        else:
            interpretation = "Frequency patterns consistent with natural image"
        
        return AnalysisResult(
            analysis_type=AnalysisType.FREQUENCY.value,
            score=score,
            confidence=min(0.85, 0.5 + abs(score - 0.5)),
            details={
                'band_energies': band_energies,
                'band_ratios': band_ratios,
                'low_freq_ratio': low_freq_ratio,
                'high_freq_ratio': high_freq_ratio,
                'dct_ratio': float(dct_ratio),
                'falloff_linearity': falloff_linearity,
            },
            visualization=magnitude_spectrum.astype(np.uint8) if self.enable_visualization else None,
            interpretation=interpretation
        )
    
    def _calculate_radial_profile(
        self,
        spectrum: np.ndarray,
        center_h: int,
        center_w: int
    ) -> np.ndarray:
        """Calculate radial average of frequency spectrum"""
        h, w = spectrum.shape
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - center_w)**2 + (y - center_h)**2).astype(int)
        
        max_r = min(center_h, center_w)
        profile = np.zeros(max_r)
        
        for i in range(max_r):
            mask = r == i
            if np.any(mask):
                profile[i] = np.mean(spectrum[mask])
        
        return profile
    
    def _analyze_frequency_falloff(self, profile: np.ndarray) -> float:
        """Analyze if frequency falloff follows 1/f pattern"""
        if len(profile) < 10:
            return 0.5
        
        # Fit log-log to check for power law
        x = np.arange(1, len(profile) + 1)
        
        # Avoid log of zero
        profile_safe = np.maximum(profile, 1e-10)
        
        try:
            # Linear regression in log-log space
            log_x = np.log(x)
            log_y = np.log(profile_safe)
            
            # Remove inf values
            valid = np.isfinite(log_x) & np.isfinite(log_y)
            if np.sum(valid) < 5:
                return 0.5
            
            slope, intercept = np.polyfit(log_x[valid], log_y[valid], 1)
            
            # Calculate R-squared
            y_pred = slope * log_x[valid] + intercept
            ss_res = np.sum((log_y[valid] - y_pred)**2)
            ss_tot = np.sum((log_y[valid] - np.mean(log_y[valid]))**2)
            r_squared = 1 - (ss_res / (ss_tot + 1e-10))
            
            return float(max(0, min(1, r_squared)))
            
        except Exception:
            return 0.5
    
    # =========================================================================
    # TEXTURE ANALYSIS
    # =========================================================================
    
    def _texture_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze texture patterns using LBP and GLCM.
        
        AI-generated images often have unnatural texture patterns
        that can be detected through statistical analysis.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with texture analysis findings
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        
        # Local Binary Pattern (LBP) Analysis
        radius = 3
        n_points = 8 * radius
        
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        
        # Calculate LBP histogram
        n_bins = n_points + 2
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        lbp_hist = lbp_hist.astype(np.float32) / lbp_hist.sum()
        
        # Calculate LBP entropy
        lbp_entropy = -np.sum(lbp_hist * np.log2(lbp_hist + 1e-10))
        max_entropy = np.log2(n_bins)
        normalized_entropy = lbp_entropy / max_entropy
        
        # LBP uniformity (ratio of uniform patterns)
        uniform_ratio = float(lbp_hist[-1])  # Last bin contains non-uniform patterns
        
        # GLCM (Gray Level Co-occurrence Matrix) Analysis
        # Quantize gray levels for GLCM
        gray_quantized = (gray // 16).astype(np.uint8)  # 16 levels
        
        # Calculate GLCM for multiple angles
        distances = [1, 2]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        glcm = graycomatrix(
            gray_quantized, 
            distances=distances, 
            angles=angles,
            levels=16,
            symmetric=True,
            normed=True
        )
        
        # GLCM properties
        contrast = float(np.mean(graycoprops(glcm, 'contrast')))
        homogeneity = float(np.mean(graycoprops(glcm, 'homogeneity')))
        energy = float(np.mean(graycoprops(glcm, 'energy')))
        correlation = float(np.mean(graycoprops(glcm, 'correlation')))
        
        # Gabor filter analysis for texture periodicity
        gabor_responses = []
        for theta in range(4):
            theta_rad = theta / 4.0 * np.pi
            for freq in [0.1, 0.2, 0.3]:
                filt_real, _ = gabor(gray, frequency=freq, theta=theta_rad)
                gabor_responses.append(np.std(filt_real))
        
        gabor_variance = float(np.var(gabor_responses))
        gabor_mean = float(np.mean(gabor_responses))
        
        # Calculate score
        score = 0.0
        
        # Low LBP entropy suggests repetitive/synthetic textures
        if normalized_entropy < 0.5:
            score += 0.25
        elif normalized_entropy < 0.65:
            score += 0.1
        
        # High uniformity in LBP patterns
        if uniform_ratio > 0.15:  # Too many non-uniform (complex) patterns
            score += 0.15
        
        # GLCM: Very high homogeneity suggests AI (too smooth)
        if homogeneity > 0.9:
            score += 0.2
        elif homogeneity > 0.8:
            score += 0.1
        
        # GLCM: Very high energy suggests AI (repetitive patterns)
        if energy > 0.5:
            score += 0.2
        elif energy > 0.3:
            score += 0.1
        
        # Low Gabor variance suggests uniform texture
        if gabor_variance < 0.01:
            score += 0.15
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Texture patterns suggest AI generation"
        elif score > 0.3:
            interpretation = "Texture patterns are ambiguous"
        else:
            interpretation = "Texture patterns consistent with natural image"
        
        return AnalysisResult(
            analysis_type=AnalysisType.TEXTURE.value,
            score=score,
            confidence=min(0.8, 0.5 + abs(score - 0.5)),
            details={
                'lbp_entropy': float(lbp_entropy),
                'normalized_entropy': float(normalized_entropy),
                'uniform_ratio': uniform_ratio,
                'glcm_contrast': contrast,
                'glcm_homogeneity': homogeneity,
                'glcm_energy': energy,
                'glcm_correlation': correlation,
                'gabor_variance': gabor_variance,
                'gabor_mean': gabor_mean,
            },
            visualization=None,
            interpretation=interpretation
        )
    
    # =========================================================================
    # EDGE ANALYSIS
    # =========================================================================
    
    def _edge_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze edge characteristics in the image.
        
        AI-generated images often have unnatural edge patterns,
        either too smooth or with characteristic artifacts.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with edge analysis findings
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        
        # Multi-scale edge detection
        edges_50 = cv2.Canny(gray, 50, 150)
        edges_100 = cv2.Canny(gray, 100, 200)
        edges_150 = cv2.Canny(gray, 150, 250)
        
        # Edge density at different thresholds
        density_50 = float(np.sum(edges_50 > 0) / edges_50.size)
        density_100 = float(np.sum(edges_100 > 0) / edges_100.size)
        density_150 = float(np.sum(edges_150 > 0) / edges_150.size)
        
        # Edge density ratio (should decrease smoothly)
        density_ratio_1 = density_100 / (density_50 + 1e-10)
        density_ratio_2 = density_150 / (density_100 + 1e-10)
        
        # Sobel gradient analysis
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        gradient_direction = np.arctan2(sobely, sobelx)
        
        # Gradient statistics
        gradient_mean = float(np.mean(gradient_magnitude))
        gradient_std = float(np.std(gradient_magnitude))
        gradient_max = float(np.max(gradient_magnitude))
        
        # Edge direction distribution (should be fairly uniform in natural images)
        direction_hist, _ = np.histogram(gradient_direction.ravel(), bins=36, range=(-np.pi, np.pi))
        direction_hist = direction_hist.astype(np.float32) / direction_hist.sum()
        direction_entropy = -np.sum(direction_hist * np.log2(direction_hist + 1e-10))
        max_direction_entropy = np.log2(36)
        normalized_direction_entropy = direction_entropy / max_direction_entropy
        
        # Edge coherence (how well edges connect)
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges_100, kernel, iterations=1)
        coherence = float(np.sum(dilated > 0) / (np.sum(edges_100 > 0) + 1))
        
        # Laplacian for edge sharpness
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_var = float(np.var(laplacian))
        
        # Calculate score
        score = 0.0
        
        # Very low edge density (too smooth)
        if density_100 < 0.01:
            score += 0.2
        
        # Unusual density ratio
        if density_ratio_1 > 0.8 or density_ratio_1 < 0.3:
            score += 0.15
        
        # Low direction entropy (edges too aligned)
        if normalized_direction_entropy < 0.7:
            score += 0.2
        elif normalized_direction_entropy < 0.8:
            score += 0.1
        
        # High edge coherence (too smooth edges)
        if coherence > 3.0:
            score += 0.2
        elif coherence > 2.5:
            score += 0.1
        
        # Low Laplacian variance (too smooth)
        if laplacian_var < 100:
            score += 0.15
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Edge patterns suggest AI generation"
        elif score > 0.3:
            interpretation = "Edge patterns are ambiguous"
        else:
            interpretation = "Edge patterns consistent with natural image"
        
        return AnalysisResult(
            analysis_type=AnalysisType.EDGE.value,
            score=score,
            confidence=min(0.8, 0.5 + abs(score - 0.5)),
            details={
                'edge_density_50': density_50,
                'edge_density_100': density_100,
                'edge_density_150': density_150,
                'density_ratio': float(density_ratio_1),
                'gradient_mean': gradient_mean,
                'gradient_std': gradient_std,
                'direction_entropy': float(normalized_direction_entropy),
                'edge_coherence': coherence,
                'laplacian_variance': laplacian_var,
            },
            visualization=edges_100 if self.enable_visualization else None,
            interpretation=interpretation
        )
    
    # =========================================================================
    # METADATA ANALYSIS
    # =========================================================================
    
    def _metadata_analysis(
        self,
        file_path: Path,
        image_pil: Image.Image
    ) -> AnalysisResult:
        """
        Analyze image metadata for AI generation indicators.
        
        AI-generated images often lack proper EXIF data or have
        telltale software signatures.
        
        Args:
            file_path: Path to the image file
            image_pil: PIL Image object
        
        Returns:
            AnalysisResult with metadata analysis findings
        """
        metadata = {}
        ai_indicators = []
        
        # Extract EXIF data
        try:
            exif = image_pil._getexif()
            if exif:
                # EXIF tag names
                from PIL.ExifTags import TAGS
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if isinstance(value, bytes):
                        try:
                            value = value.decode('utf-8', errors='ignore')
                        except:
                            value = str(value)
                    metadata[tag] = value
        except Exception as e:
            logger.debug(f"Error reading EXIF: {e}")
        
        # Check for camera information
        has_camera_info = any(
            key in metadata 
            for key in ['Make', 'Model', 'LensModel', 'LensMake']
        )
        
        # Check for GPS data (real photos often have GPS)
        has_gps = 'GPSInfo' in metadata
        
        # Check for software field
        software = str(metadata.get('Software', '')).lower()
        
        # Known AI generation software signatures
        ai_software_signatures = [
            'midjourney', 'dall-e', 'dall·e', 'stable diffusion',
            'novelai', 'dreamstudio', 'craiyon', 'jasper',
            'nightcafe', 'artbreeder', 'runway', 'leonardo',
            'adobe firefly', 'bing image creator', 'ideogram',
            'playground ai', 'lexica', 'diffusion'
        ]
        
        has_ai_software = any(sig in software for sig in ai_software_signatures)
        
        # Check for editing software (might indicate post-processing)
        editing_software = [
            'photoshop', 'gimp', 'lightroom', 'affinity',
            'capture one', 'luminar', 'darktable'
        ]
        has_editing_software = any(sig in software for sig in editing_software)
        
        # File format specific checks
        file_ext = file_path.suffix.lower()
        
        # PNG specific: Check for tEXt chunks (often contain AI metadata)
        png_ai_metadata = False
        if file_ext == '.png':
            try:
                with open(file_path, 'rb') as f:
                    content = f.read(4096).decode('utf-8', errors='ignore').lower()
                    if any(sig in content for sig in ai_software_signatures):
                        png_ai_metadata = True
                        ai_indicators.append("AI signature found in PNG metadata")
            except:
                pass
        
        # Calculate score
        score = 0.0
        
        # No camera info suggests AI
        if not has_camera_info:
            score += 0.2
            ai_indicators.append("No camera information in EXIF")
        
        # No EXIF at all is very suspicious
        if not metadata:
            score += 0.15
            ai_indicators.append("No EXIF metadata present")
        
        # AI software detected
        if has_ai_software:
            score += 0.4
            ai_indicators.append(f"AI software signature detected: {software}")
        
        # PNG AI metadata
        if png_ai_metadata:
            score += 0.3
        
        # No GPS is slightly suspicious (but common)
        if not has_gps and has_camera_info:
            score += 0.05
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Metadata suggests AI generation: " + ", ".join(ai_indicators)
        elif score > 0.3:
            interpretation = "Metadata is ambiguous"
        else:
            interpretation = "Metadata consistent with camera capture"
        
        return AnalysisResult(
            analysis_type=AnalysisType.METADATA.value,
            score=score,
            confidence=min(0.9 if has_ai_software else 0.6, 0.5 + abs(score - 0.5)),
            details={
                'has_exif': bool(metadata),
                'has_camera_info': has_camera_info,
                'has_gps': has_gps,
                'software': software if software else None,
                'has_ai_software_signature': has_ai_software,
                'has_editing_software': has_editing_software,
                'ai_indicators': ai_indicators,
                'exif_fields_count': len(metadata),
            },
            visualization=None,
            interpretation=interpretation
        )
    
    # =========================================================================
    # STATISTICAL ANALYSIS
    # =========================================================================
    
    def _statistical_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Perform statistical analysis on pixel values.
        
        AI-generated images often have different statistical properties
        than natural images.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with statistical analysis findings
        """
        # Analyze each channel
        channels = cv2.split(image_bgr)
        channel_stats = []
        
        for i, channel in enumerate(channels):
            flat = channel.flatten().astype(np.float64)
            
            stats_dict = {
                'mean': float(np.mean(flat)),
                'std': float(np.std(flat)),
                'skewness': float(stats.skew(flat)),
                'kurtosis': float(stats.kurtosis(flat)),
                'min': float(np.min(flat)),
                'max': float(np.max(flat)),
            }
            channel_stats.append(stats_dict)
        
        # Histogram analysis
        hist_features = []
        for channel in channels:
            hist = cv2.calcHist([channel], [0], None, [256], [0, 256])
            hist = hist.flatten() / hist.sum()
            
            # Histogram entropy
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            
            # Histogram peaks (modes)
            peaks, _ = signal.find_peaks(hist, height=0.01)
            
            hist_features.append({
                'entropy': float(entropy),
                'num_peaks': len(peaks),
                'peak_positions': peaks.tolist()[:5],  # Top 5 peaks
            })
        
        # Cross-channel statistics
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).flatten().astype(np.float64)
        
        # Benford's Law analysis (first digit distribution)
        # Natural images often follow Benford's Law in DCT coefficients
        benford_score = self._analyze_benford_law(image_bgr)
        
        # Bit plane analysis
        bit_plane_scores = self._analyze_bit_planes(image_bgr)
        
        # Calculate overall score
        score = 0.0
        
        # Check for unusual kurtosis (AI often has different distributions)
        mean_kurtosis = np.mean([s['kurtosis'] for s in channel_stats])
        if mean_kurtosis < -0.5 or mean_kurtosis > 3:
            score += 0.15
        
        # Check histogram entropy
        mean_entropy = np.mean([h['entropy'] for h in hist_features])
        if mean_entropy < 5.5:  # Low entropy suggests limited color range
            score += 0.15
        elif mean_entropy > 7.5:  # Very high entropy is also unusual
            score += 0.1
        
        # Benford's Law deviation
        if benford_score < 0.7:
            score += 0.25
        elif benford_score < 0.85:
            score += 0.1
        
        # Bit plane analysis
        mean_bit_score = np.mean(list(bit_plane_scores.values()))
        if mean_bit_score > 0.6:
            score += 0.2
        elif mean_bit_score > 0.4:
            score += 0.1
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Statistical patterns suggest AI generation"
        elif score > 0.3:
            interpretation = "Statistical patterns are ambiguous"
        else:
            interpretation = "Statistical patterns consistent with natural image"
        
        return AnalysisResult(
            analysis_type=AnalysisType.STATISTICAL.value,
            score=score,
            confidence=min(0.75, 0.5 + abs(score - 0.5)),
            details={
                'channel_stats': channel_stats,
                'histogram_features': hist_features,
                'benford_score': benford_score,
                'bit_plane_scores': bit_plane_scores,
                'mean_kurtosis': float(mean_kurtosis),
                'mean_histogram_entropy': float(mean_entropy),
            },
            visualization=None,
            interpretation=interpretation
        )
    
    def _analyze_benford_law(self, image_bgr: np.ndarray) -> float:
        """
        Analyze DCT coefficients against Benford's Law.
        Natural images tend to follow Benford's Law distribution.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Apply DCT
        dct_result = fftpack.dct(fftpack.dct(gray.T, norm='ortho').T, norm='ortho')
        
        # Get first digits of non-zero coefficients
        flat = np.abs(dct_result.flatten())
        flat = flat[flat > 0.1]  # Filter very small values
        
        if len(flat) < 100:
            return 0.5
        
        # Extract first digits
        first_digits = []
        for val in flat[:10000]:  # Sample for efficiency
            digit_str = f"{val:.10f}".replace('-', '').replace('.', '').lstrip('0')
            if digit_str:
                first_digits.append(int(digit_str[0]))
        
        if not first_digits:
            return 0.5
        
        # Calculate observed distribution
        observed = np.zeros(9)
        for d in first_digits:
            if 1 <= d <= 9:
                observed[d-1] += 1
        observed = observed / observed.sum()
        
        # Benford's Law expected distribution
        expected = np.array([np.log10(1 + 1/d) for d in range(1, 10)])
        
        # Chi-squared test
        chi_sq = np.sum((observed - expected)**2 / expected)
        
        # Convert to 0-1 score (lower chi-squared = better fit)
        score = np.exp(-chi_sq / 10)
        
        return float(score)
    
    def _analyze_bit_planes(self, image_bgr: np.ndarray) -> Dict[str, float]:
        """
        Analyze bit planes for anomalies.
        AI images may have unusual bit plane patterns.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        scores = {}
        
        for bit in range(8):
            # Extract bit plane
            plane = (gray >> bit) & 1
            
            # Calculate randomness (entropy)
            ones_ratio = np.sum(plane) / plane.size
            
            # Ideal random would be 0.5
            deviation = abs(ones_ratio - 0.5) * 2
            
            # Check for patterns
            # LSB should be relatively random in natural images
            if bit == 0:
                # Run length analysis for LSB
                runs = np.diff(np.where(np.diff(plane.flatten()) != 0)[0])
                if len(runs) > 10:
                    run_variance = np.var(runs)
                    # Low variance suggests repetitive patterns
                    pattern_score = min(1, max(0, 1 - run_variance / 10))
                else:
                    pattern_score = 0.5
                
                scores[f'bit_{bit}'] = float((deviation + pattern_score) / 2)
            else:
                scores[f'bit_{bit}'] = float(deviation)
        
        return scores
    
    # =========================================================================
    # CHROMATIC ABERRATION ANALYSIS
    # =========================================================================
    
    def _chromatic_aberration_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze chromatic aberration patterns.
        
        Real camera lenses produce characteristic chromatic aberration,
        which is typically absent in AI-generated images.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with chromatic aberration findings
        """
        b, g, r = cv2.split(image_bgr)
        
        # Detect edges in each channel
        edges_b = cv2.Canny(b, 50, 150)
        edges_g = cv2.Canny(g, 50, 150)
        edges_r = cv2.Canny(r, 50, 150)
        
        # Calculate edge displacement between channels
        # Real chromatic aberration causes color fringing at edges
        
        # Find edge locations
        edge_points_g = np.array(np.where(edges_g > 0)).T
        
        if len(edge_points_g) < 100:
            return AnalysisResult(
                analysis_type=AnalysisType.CHROMATIC.value,
                score=0.5,
                confidence=0.3,
                details={'error': 'Not enough edges for analysis'},
                interpretation="Insufficient edges for chromatic aberration analysis"
            )
        
        # Sample edge points
        sample_indices = np.random.choice(len(edge_points_g), min(500, len(edge_points_g)), replace=False)
        sample_points = edge_points_g[sample_indices]
        
        # Calculate channel offsets at edge locations
        offsets_rb = []
        offsets_bg = []
        
        for point in sample_points:
            y, x = point
            
            # Check surrounding area for channel misalignment
            if 3 <= y < image_bgr.shape[0] - 3 and 3 <= x < image_bgr.shape[1] - 3:
                region_r = r[y-2:y+3, x-2:x+3].astype(np.float32)
                region_g = g[y-2:y+3, x-2:x+3].astype(np.float32)
                region_b = b[y-2:y+3, x-2:x+3].astype(np.float32)
                
                # Calculate centroid difference
                if np.sum(region_r) > 0 and np.sum(region_g) > 0:
                    # Gradient-based offset estimation
                    grad_r_x = cv2.Sobel(region_r, cv2.CV_32F, 1, 0, ksize=3)
                    grad_g_x = cv2.Sobel(region_g, cv2.CV_32F, 1, 0, ksize=3)
                    
                    offset = np.mean(np.abs(grad_r_x - grad_g_x))
                    offsets_rb.append(offset)
        
        # Calculate statistics
        if offsets_rb:
            mean_offset = float(np.mean(offsets_rb))
            std_offset = float(np.std(offsets_rb))
            
            # Real chromatic aberration increases toward image edges
            h, w = image_bgr.shape[:2]
            center_y, center_x = h // 2, w // 2
            
            edge_offsets = []
            center_offsets = []
            
            for i, point in enumerate(sample_points):
                y, x = point
                dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                max_dist = np.sqrt(center_x**2 + center_y**2)
                
                if i < len(offsets_rb):
                    if dist_from_center > max_dist * 0.6:
                        edge_offsets.append(offsets_rb[i])
                    elif dist_from_center < max_dist * 0.3:
                        center_offsets.append(offsets_rb[i])
            
            # Real CA should show more aberration at edges
            if edge_offsets and center_offsets:
                radial_gradient = np.mean(edge_offsets) / (np.mean(center_offsets) + 1e-10)
            else:
                radial_gradient = 1.0
        else:
            mean_offset = 0.0
            std_offset = 0.0
            radial_gradient = 1.0
        
        # Calculate score
        score = 0.0
        
        # No chromatic aberration suggests AI
        if mean_offset < 1.0:
            score += 0.3
        elif mean_offset < 2.0:
            score += 0.15
        
        # No radial gradient suggests AI
        if radial_gradient < 1.1:
            score += 0.25
        elif radial_gradient < 1.3:
            score += 0.1
        
        # Very uniform aberration suggests AI
        if std_offset < 0.5 and mean_offset > 0:
            score += 0.2
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Absence of chromatic aberration suggests AI generation"
        elif score > 0.3:
            interpretation = "Chromatic aberration patterns are ambiguous"
        else:
            interpretation = "Chromatic aberration consistent with camera lens"
        
        return AnalysisResult(
            analysis_type=AnalysisType.CHROMATIC.value,
            score=score,
            confidence=min(0.7, 0.5 + abs(score - 0.5)),
            details={
                'mean_offset': mean_offset,
                'std_offset': std_offset,
                'radial_gradient': float(radial_gradient),
                'sample_size': len(offsets_rb),
            },
            visualization=None,
            interpretation=interpretation
        )
    
    # =========================================================================
    # COPY-MOVE DETECTION
    # =========================================================================
    
    def _copy_move_detection(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Detect copy-move forgery in the image.
        
        While primarily for detecting manual editing, AI images
        sometimes exhibit repetitive patterns similar to copy-move.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with copy-move detection findings
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        
        # Use ORB features for detecting similar regions
        orb = cv2.ORB_create(nfeatures=1000)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        
        if descriptors is None or len(keypoints) < 10:
            return AnalysisResult(
                analysis_type=AnalysisType.COPY_MOVE.value,
                score=0.5,
                confidence=0.3,
                details={'error': 'Not enough features detected'},
                interpretation="Insufficient features for copy-move analysis"
            )
        
        # Find similar descriptors
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(descriptors, descriptors, k=2)
        
        # Filter matches (exclude self-matches and very close matches)
        suspicious_matches = []
        for m, n in matches:
            if m.distance < 0.6 * n.distance:
                pt1 = keypoints[m.queryIdx].pt
                pt2 = keypoints[m.trainIdx].pt
                
                # Distance between matched points
                dist = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
                
                # Suspicious if similar but not too close
                if 50 < dist < max(gray.shape) * 0.5:
                    suspicious_matches.append({
                        'pt1': pt1,
                        'pt2': pt2,
                        'distance': dist,
                        'similarity': m.distance
                    })
        
        # Analyze match clusters
        num_suspicious = len(suspicious_matches)
        total_keypoints = len(keypoints)
        suspicious_ratio = num_suspicious / (total_keypoints + 1)
        
        # Block-based similarity check
        block_similarity = self._check_block_similarity(gray)
        
        # Calculate score
        score = 0.0
        
        # High number of suspicious matches suggests repetitive patterns
        if suspicious_ratio > 0.2:
            score += 0.3
        elif suspicious_ratio > 0.1:
            score += 0.15
        
        # High block similarity suggests AI
        if block_similarity > 0.8:
            score += 0.35
        elif block_similarity > 0.6:
            score += 0.2
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Repetitive patterns detected - possible AI generation"
        elif score > 0.3:
            interpretation = "Some repetitive patterns detected"
        else:
            interpretation = "No significant repetitive patterns found"
        
        return AnalysisResult(
            analysis_type=AnalysisType.COPY_MOVE.value,
            score=score,
            confidence=min(0.7, 0.5 + abs(score - 0.5)),
            details={
                'total_keypoints': total_keypoints,
                'suspicious_matches': num_suspicious,
                'suspicious_ratio': float(suspicious_ratio),
                'block_similarity': block_similarity,
            },
            visualization=None,
            interpretation=interpretation
        )
    
    def _check_block_similarity(self, gray: np.ndarray, block_size: int = 32) -> float:
        """Check for similar blocks throughout the image"""
        h, w = gray.shape
        blocks = []
        
        # Extract blocks
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                blocks.append(block.flatten())
        
        if len(blocks) < 4:
            return 0.5
        
        # Compare blocks
        blocks = np.array(blocks)
        
        # Compute pairwise correlations (sample for efficiency)
        n_samples = min(100, len(blocks))
        indices = np.random.choice(len(blocks), n_samples, replace=False)
        
        high_similarity_count = 0
        total_comparisons = 0
        
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                corr = np.corrcoef(blocks[indices[i]], blocks[indices[j]])[0, 1]
                if corr > 0.9:  # High similarity threshold
                    high_similarity_count += 1
                total_comparisons += 1
        
        if total_comparisons == 0:
            return 0.5
        
        return float(high_similarity_count / total_comparisons)
    
    # =========================================================================
    # COMPRESSION ANALYSIS
    # =========================================================================
    
    def _compression_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze compression characteristics.
        
        Detects double compression and other compression anomalies
        that might indicate AI generation or manipulation.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with compression analysis findings
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # DCT coefficient analysis for compression detection
        h, w = gray.shape
        block_size = 8
        
        # Analyze DCT coefficients in each block
        dct_histograms = {i: [] for i in range(64)}
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
                
                # Store DCT coefficients
                for idx in range(64):
                    row, col = idx // 8, idx % 8
                    dct_histograms[idx].append(dct_block[row, col])
        
        # Analyze first AC coefficient for double compression
        if dct_histograms[1]:
            ac1_coeffs = np.array(dct_histograms[1])
            
            # Check for periodic gaps in histogram (double compression indicator)
            hist, bins = np.histogram(ac1_coeffs, bins=100)
            hist_normalized = hist / (hist.sum() + 1e-10)
            
            # Look for periodicity using FFT
            fft_hist = np.abs(np.fft.fft(hist_normalized))
            
            # Strong peaks suggest double compression
            peaks, _ = signal.find_peaks(fft_hist[1:50], height=0.1)
            double_compression_indicator = len(peaks) > 2
        else:
            double_compression_indicator = False
        
        # Blocking artifact measurement
        blocking_score = self._measure_blocking_artifacts(gray)
        
        # Quality estimation
        estimated_quality = self._estimate_jpeg_quality(gray)
        
        # Calculate score
        score = 0.0
        
        # Double compression is suspicious for AI images claiming to be original
        if double_compression_indicator:
            score += 0.15  # Could be normal for shared images
        
        # Very low blocking suggests no JPEG compression (suspicious for photos)
        if blocking_score < 0.2:
            score += 0.3
        elif blocking_score < 0.4:
            score += 0.15
        
        # Very high estimated quality might suggest AI
        if estimated_quality > 95:
            score += 0.2
        elif estimated_quality > 90:
            score += 0.1
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Compression patterns suggest AI generation"
        elif score > 0.3:
            interpretation = "Compression patterns are ambiguous"
        else:
            interpretation = "Compression patterns consistent with camera/normal image"
        
        return AnalysisResult(
            analysis_type=AnalysisType.COMPRESSION.value,
            score=score,
            confidence=min(0.75, 0.5 + abs(score - 0.5)),
            details={
                'double_compression_detected': double_compression_indicator,
                'blocking_score': blocking_score,
                'estimated_quality': estimated_quality,
            },
            visualization=None,
            interpretation=interpretation
        )
    
    def _measure_blocking_artifacts(self, gray: np.ndarray) -> float:
        """Measure JPEG blocking artifacts"""
        h, w = gray.shape
        
        # Calculate differences at 8-pixel boundaries
        boundary_diffs = []
        non_boundary_diffs = []
        
        for i in range(1, h):
            diff = np.mean(np.abs(gray[i, :].astype(np.float32) - gray[i-1, :].astype(np.float32)))
            if i % 8 == 0:
                boundary_diffs.append(diff)
            else:
                non_boundary_diffs.append(diff)
        
        if not boundary_diffs or not non_boundary_diffs:
            return 0.5
        
        # Ratio of boundary to non-boundary differences
        ratio = np.mean(boundary_diffs) / (np.mean(non_boundary_diffs) + 1e-10)
        
        # Higher ratio indicates more blocking artifacts
        return float(min(1, max(0, (ratio - 1) * 2)))
    
    def _estimate_jpeg_quality(self, gray: np.ndarray) -> float:
        """Estimate JPEG quality level"""
        # Use DCT coefficient distribution to estimate quality
        h, w = gray.shape
        
        if h < 8 or w < 8:
            return 85.0
        
        # Analyze a few blocks
        block = gray[:8, :8]
        dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
        
        # High frequency energy ratio
        total_energy = np.sum(np.abs(dct_block))
        hf_energy = np.sum(np.abs(dct_block[4:, 4:]))
        
        hf_ratio = hf_energy / (total_energy + 1e-10)
        
        # Higher HF ratio suggests higher quality
        estimated_quality = 50 + hf_ratio * 50
        
        return float(min(100, max(1, estimated_quality)))
    
    # =========================================================================
    # SHADOW ANALYSIS
    # =========================================================================
    
    def _shadow_analysis(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray
    ) -> AnalysisResult:
        """
        Analyze shadow consistency in the image.
        
        AI-generated images sometimes have inconsistent shadows
        or lighting that doesn't match a single light source.
        
        Args:
            image_bgr: Image in BGR format
            image_rgb: Image in RGB format
        
        Returns:
            AnalysisResult with shadow analysis findings
        """
        # Convert to different color spaces for analysis
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        
        # Identify potential shadow regions (low value, low saturation)
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]
        
        # Shadow mask (dark areas)
        shadow_mask = (v_channel < 80) & (s_channel < 50)
        
        # Highlight mask (bright areas)
        highlight_mask = v_channel > 200
        
        # Analyze shadow distribution
        shadow_ratio = float(np.sum(shadow_mask) / shadow_mask.size)
        highlight_ratio = float(np.sum(highlight_mask) / highlight_mask.size)
        
        # Check shadow gradient consistency
        gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        gradient_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        gradient_direction = np.arctan2(gradient_y, gradient_x)
        
        # In natural images with single light source, shadows have consistent direction
        if np.sum(shadow_mask) > 100:
            shadow_directions = gradient_direction[shadow_mask]
            direction_std = float(np.std(shadow_directions))
        else:
            direction_std = 1.0
        
        # Analyze lighting consistency using LAB
        l_channel = lab[:, :, 0]
        
        # Check for multiple distinct brightness peaks (multiple light sources)
        l_hist, _ = np.histogram(l_channel, bins=50, range=(0, 255))
        peaks, properties = signal.find_peaks(l_hist, height=l_hist.max() * 0.1, distance=5)
        
        num_light_peaks = len(peaks)
        
        # Calculate score
        score = 0.0
        
        # No shadows might suggest AI (depends on scene)
        if shadow_ratio < 0.01:
            score += 0.1
        
        # Very uniform shadow directions might suggest AI
        if direction_std < 0.3 and shadow_ratio > 0.05:
            score += 0.15
        
        # Multiple light sources not matching typical scenarios
        if num_light_peaks > 4:
            score += 0.2
        elif num_light_peaks == 1 and shadow_ratio > 0.1:
            # Unusual: shadows but only one brightness peak
            score += 0.1
        
        # Check for impossible shadows (shadows in wrong direction)
        # This would require more complex analysis
        
        score = min(1.0, score)
        
        if score > 0.5:
            interpretation = "Shadow/lighting inconsistencies suggest AI generation"
        elif score > 0.3:
            interpretation = "Shadow patterns are ambiguous"
        else:
            interpretation = "Shadow patterns appear natural"
        
        return AnalysisResult(
            analysis_type=AnalysisType.SHADOW.value,
            score=score,
            confidence=min(0.6, 0.4 + abs(score - 0.5)),
            details={
                'shadow_ratio': shadow_ratio,
                'highlight_ratio': highlight_ratio,
                'shadow_direction_std': direction_std,
                'num_brightness_peaks': num_light_peaks,
            },
            visualization=None,
            interpretation=interpretation
        )
    
    # =========================================================================
    # RESULT COMBINATION
    # =========================================================================
    
    def _combine_results(
        self,
        analysis_results: Dict[str, AnalysisResult]
    ) -> Dict[str, float]:
        """
        Combine individual analysis results into final scores.
        
        Args:
            analysis_results: Dictionary of analysis results
        
        Returns:
            Dictionary with combined scores
        """
        if not analysis_results:
            return {'weighted_average': 0.5, 'confidence': 0.0}
        
        # Calculate weighted average
        total_weight = 0.0
        weighted_sum = 0.0
        confidence_sum = 0.0
        
        individual_scores = {}
        
        for analysis_type, result in analysis_results.items():
            weight = self.analysis_weights.get(analysis_type, 0.1)
            
            weighted_sum += result.score * weight * result.confidence
            total_weight += weight * result.confidence
            confidence_sum += result.confidence
            
            individual_scores[analysis_type] = result.score
        
        if total_weight > 0:
            weighted_average = weighted_sum / total_weight
        else:
            weighted_average = 0.5
        
        # Calculate overall confidence
        if analysis_results:
            avg_confidence = confidence_sum / len(analysis_results)
        else:
            avg_confidence = 0.0
        
        # Agreement bonus: if multiple analyses agree, boost confidence
        scores = [r.score for r in analysis_results.values()]
        if scores:
            score_std = np.std(scores)
            agreement_bonus = max(0, 0.2 - score_std)
            avg_confidence = min(1.0, avg_confidence + agreement_bonus)
        
        return {
            'weighted_average': float(weighted_average),
            'confidence': float(avg_confidence),
            'individual_scores': individual_scores,
            'num_analyses': len(analysis_results),
            'score_std': float(np.std(scores)) if scores else 0.0,
        }
    
    def _determine_verdict(
        self,
        ai_probability: float,
        confidence: float
    ) -> str:
        """
        Determine the final verdict based on probability and confidence.
        
        Args:
            ai_probability: Probability of AI generation (0-1)
            confidence: Confidence in the result (0-1)
        
        Returns:
            Verdict string
        """
        if confidence < 0.3:
            return "inconclusive"
        
        if ai_probability >= 0.7:
            if confidence >= 0.7:
                return "highly_likely_ai"
            else:
                return "likely_ai"
        elif ai_probability >= 0.5:
            return "possibly_ai"
        elif ai_probability >= 0.3:
            return "possibly_authentic"
        else:
            if confidence >= 0.7:
                return "likely_authentic"
            else:
                return "possibly_authentic"
    
    def _generate_recommendations(
        self,
        ai_probability: float,
        confidence: float,
        analysis_results: Dict[str, AnalysisResult]
    ) -> List[str]:
        """
        Generate recommendations based on analysis results.
        
        Args:
            ai_probability: Probability of AI generation
            confidence: Confidence score
            analysis_results: Individual analysis results
        
        Returns:
            List of recommendation strings
        """
        recommendations = []
        
        if confidence < 0.4:
            recommendations.append(
                "Low confidence in results. Consider analyzing higher resolution image."
            )
        
        if ai_probability > 0.6:
            recommendations.append(
                "This image shows signs of AI generation. Verify source before use."
            )
            
            # Add specific recommendations based on which analyses flagged it
            high_score_analyses = [
                name for name, result in analysis_results.items()
                if result.score > 0.6
            ]
            
            if 'metadata_analysis' in high_score_analyses:
                recommendations.append(
                    "Metadata indicates AI generation software was used."
                )
            
            if 'noise_analysis' in high_score_analyses:
                recommendations.append(
                    "Noise patterns are inconsistent with camera capture."
                )
        
        elif ai_probability < 0.3:
            recommendations.append(
                "Image appears to be authentic based on forensic analysis."
            )
        
        else:
            recommendations.append(
                "Results are inconclusive. Additional verification recommended."
            )
        
        return recommendations


# =============================================================================
# SINGLETON ACCESSOR
# =============================================================================

_forensic_analyzer_instance = None


def get_forensic_analyzer() -> ForensicAnalyzer:
    """
    Get singleton instance of ForensicAnalyzer.
    
    Returns:
        ForensicAnalyzer: Singleton instance
    """
    global _forensic_analyzer_instance
    
    if _forensic_analyzer_instance is None:
        _forensic_analyzer_instance = ForensicAnalyzer()
    
    return _forensic_analyzer_instance 