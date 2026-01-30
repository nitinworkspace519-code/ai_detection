"""
Video AI Detection Module
=========================
Comprehensive video analysis system to detect AI-generated videos.
Includes temporal analysis, motion analysis, audio analysis, and deep learning.

Author: AI Detection System
Version: 1.0.0
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import logging
import tempfile
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from scipy import signal, stats
from scipy.fftpack import fft, dct
from skimage import feature, filters, measure
import warnings

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Data class to store video metadata"""
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float
    codec: str
    has_audio: bool


@dataclass
class FrameAnalysisResult:
    """Data class for individual frame analysis"""
    frame_index: int
    ai_probability: float
    features: Dict[str, Any]
    quality_score: float


class Video3DCNN(nn.Module):
    """
    3D Convolutional Neural Network for video analysis.
    Captures temporal patterns across video frames.
    """
    
    def __init__(self, num_classes: int = 2):
        super(Video3DCNN, self).__init__()
        
        # 3D Convolutional layers
        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        )
        
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        self.conv3d_4 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))
        )
        
        # Adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool3d((1, 4, 4))
        
        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Linear(256 * 1 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network"""
        x = self.conv3d_1(x)
        x = self.conv3d_2(x)
        x = self.conv3d_3(x)
        x = self.conv3d_4(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class TemporalConsistencyNetwork(nn.Module):
    """
    Network to analyze temporal consistency between frames.
    Detects unnatural transitions and flickering.
    """
    
    def __init__(self):
        super(TemporalConsistencyNetwork, self).__init__()
        
        # Siamese-like architecture for frame comparison
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        
        # Comparison network
        self.comparator = nn.Sequential(
            nn.Linear(128 * 8 * 8 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, frame1: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        """Compare two consecutive frames"""
        feat1 = self.feature_extractor(frame1)
        feat2 = self.feature_extractor(frame2)
        
        feat1 = feat1.view(feat1.size(0), -1)
        feat2 = feat2.view(feat2.size(0), -1)
        
        combined = torch.cat([feat1, feat2], dim=1)
        consistency_score = self.comparator(combined)
        
        return consistency_score


class VideoDetector:
    """
    Main class for AI video detection.
    Combines multiple analysis techniques to determine if a video is AI-generated.
    
    Analysis Methods:
    1. Deep Learning (3D CNN) - Analyzes spatiotemporal patterns
    2. Temporal Consistency - Checks frame-to-frame consistency
    3. Motion Analysis - Analyzes optical flow and motion patterns
    4. Audio Analysis - Analyzes audio for synthetic patterns
    5. Forensic Analysis - Traditional forensic techniques on frames
    6. Face Analysis - Specific analysis for deepfakes
    """
    
    def __init__(self):
        """Initialize the video detector with all required models"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"VideoDetector initialized on device: {self.device}")
        
        # Initialize models
        self._initialize_models()
        
        # Analysis weights for combining results
        self.analysis_weights = {
            'deep_learning': 0.30,
            'temporal_consistency': 0.25,
            'motion_analysis': 0.20,
            'forensic_analysis': 0.15,
            'audio_analysis': 0.10,
        }
    
    def _initialize_models(self):
        """Initialize all neural network models"""
        try:
            # 3D CNN for video classification
            self.video_3dcnn = Video3DCNN(num_classes=2).to(self.device)
            self.video_3dcnn.eval()
            
            # Temporal consistency network
            self.temporal_net = TemporalConsistencyNetwork().to(self.device)
            self.temporal_net.eval()
            
            logger.info("Video detection models initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            raise
    
    def analyze_video(self, video_path: str) -> Dict[str, Any]:
        """
        Comprehensive video analysis for AI detection.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary containing all analysis results
        """
        start_time = time.time()
        
        try:
            # Validate video file
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video file not found: {video_path}")
            
            # Get video metadata
            metadata = self._get_video_metadata(video_path)
            logger.info(f"Analyzing video: {metadata.duration:.2f}s, {metadata.total_frames} frames")
            
            # Extract frames for analysis
            frames = self._extract_frames(video_path, metadata)
            
            if len(frames) == 0:
                raise ValueError("No frames could be extracted from video")
            
            logger.info(f"Extracted {len(frames)} frames for analysis")
            
            # Perform all analyses
            results = {
                'metadata': self._metadata_to_dict(metadata),
                'deep_learning': self._deep_learning_analysis(frames),
                'temporal_consistency': self._temporal_consistency_analysis(frames),
                'motion_analysis': self._motion_analysis(frames, video_path),
                'forensic_analysis': self._forensic_analysis(frames),
                'audio_analysis': self._audio_analysis(video_path, metadata),
                'face_analysis': self._face_analysis(frames),
            }
            
            # Combine all results
            final_result = self._combine_results(results)
            
            # Add processing info
            processing_time = time.time() - start_time
            final_result['processing_time'] = processing_time
            final_result['frames_analyzed'] = len(frames)
            final_result['model_version'] = '1.0.0'
            
            logger.info(f"Video analysis completed in {processing_time:.2f}s")
            
            return final_result
            
        except Exception as e:
            logger.error(f"Error analyzing video: {e}")
            raise
    
    def _get_video_metadata(self, video_path: str) -> VideoMetadata:
        """Extract metadata from video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec_str = "".join([chr((codec >> 8 * i) & 0xFF) for i in range(4)])
        
        duration = total_frames / fps if fps > 0 else 0
        
        cap.release()
        
        # Check for audio (simplified check)
        has_audio = self._check_audio(video_path)
        
        return VideoMetadata(
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration=duration,
            codec=codec_str,
            has_audio=has_audio
        )
    
    def _check_audio(self, video_path: str) -> bool:
        """Check if video has audio track"""
        try:
            from moviepy.editor import VideoFileClip
            clip = VideoFileClip(video_path)
            has_audio = clip.audio is not None
            clip.close()
            return has_audio
        except:
            return False
    
    def _metadata_to_dict(self, metadata: VideoMetadata) -> Dict[str, Any]:
        """Convert VideoMetadata to dictionary"""
        return {
            'width': metadata.width,
            'height': metadata.height,
            'fps': metadata.fps,
            'total_frames': metadata.total_frames,
            'duration': metadata.duration,
            'codec': metadata.codec,
            'has_audio': metadata.has_audio,
        }
    
    def _extract_frames(
        self, 
        video_path: str, 
        metadata: VideoMetadata,
        max_frames: int = 60,
        target_size: Tuple[int, int] = (224, 224)
    ) -> List[np.ndarray]:
        """
        Extract key frames from video for analysis.
        
        Args:
            video_path: Path to video file
            metadata: Video metadata
            max_frames: Maximum number of frames to extract
            target_size: Target frame size for analysis
            
        Returns:
            List of extracted frames as numpy arrays
        """
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return frames
        
        # Calculate frame interval
        total_frames = metadata.total_frames
        interval = max(1, total_frames // max_frames)
        
        frame_idx = 0
        extracted = 0
        
        while cap.isOpened() and extracted < max_frames:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_idx % interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Resize frame
                frame_resized = cv2.resize(frame_rgb, target_size)
                
                frames.append(frame_resized)
                extracted += 1
            
            frame_idx += 1
        
        cap.release()
        
        return frames
    
    def _deep_learning_analysis(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Perform deep learning analysis using 3D CNN.
        
        Args:
            frames: List of video frames
            
        Returns:
            Dictionary containing deep learning analysis results
        """
        try:
            # Prepare frames for 3D CNN (batch, channels, depth, height, width)
            frames_tensor = self._prepare_frames_for_3dcnn(frames)
            
            with torch.no_grad():
                # Get model predictions
                output = self.video_3dcnn(frames_tensor)
                probabilities = torch.softmax(output, dim=1)
                
                ai_probability = float(probabilities[0][1])
                human_probability = float(probabilities[0][0])
            
            # Analyze individual frames for per-frame scores
            per_frame_scores = self._analyze_individual_frames(frames)
            
            return {
                'ai_probability': ai_probability,
                'human_probability': human_probability,
                'prediction': 'ai' if ai_probability > 0.5 else 'human',
                'per_frame_scores': per_frame_scores,
                'score_variance': float(np.var(per_frame_scores)),
                'score_mean': float(np.mean(per_frame_scores)),
            }
            
        except Exception as e:
            logger.error(f"Deep learning analysis error: {e}")
            return {
                'ai_probability': 0.5,
                'human_probability': 0.5,
                'prediction': 'uncertain',
                'error': str(e)
            }
    
    def _prepare_frames_for_3dcnn(
        self, 
        frames: List[np.ndarray],
        target_depth: int = 16
    ) -> torch.Tensor:
        """
        Prepare frames for 3D CNN input.
        
        Args:
            frames: List of frames
            target_depth: Target temporal depth
            
        Returns:
            Tensor of shape (1, 3, depth, height, width)
        """
        # Sample or pad frames to target depth
        if len(frames) > target_depth:
            indices = np.linspace(0, len(frames) - 1, target_depth, dtype=int)
            selected_frames = [frames[i] for i in indices]
        else:
            # Pad with last frame if not enough frames
            selected_frames = frames + [frames[-1]] * (target_depth - len(frames))
        
        # Stack and normalize frames
        frames_array = np.array(selected_frames, dtype=np.float32) / 255.0
        
        # Transpose to (depth, height, width, channels)
        frames_array = frames_array.transpose(0, 3, 1, 2)  # (D, C, H, W)
        
        # Add batch dimension and rearrange to (B, C, D, H, W)
        frames_tensor = torch.from_numpy(frames_array).unsqueeze(0)
        frames_tensor = frames_tensor.permute(0, 2, 1, 3, 4)  # (B, C, D, H, W)
        
        return frames_tensor.to(self.device)
    
    def _analyze_individual_frames(self, frames: List[np.ndarray]) -> List[float]:
        """Analyze each frame individually for AI probability"""
        scores = []
        
        for frame in frames[::3]:  # Sample every 3rd frame for speed
            # Simple feature-based scoring
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            
            # Calculate features
            edge_density = self._calculate_edge_density(gray)
            noise_level = self._calculate_noise_level(gray)
            texture_score = self._calculate_texture_score(gray)
            
            # Combined score (higher = more likely AI)
            score = (edge_density * 0.3 + noise_level * 0.4 + texture_score * 0.3)
            scores.append(float(score))
        
        return scores
    
    def _calculate_edge_density(self, gray_image: np.ndarray) -> float:
        """Calculate edge density in image"""
        edges = cv2.Canny(gray_image, 50, 150)
        density = np.sum(edges > 0) / edges.size
        return density
    
    def _calculate_noise_level(self, gray_image: np.ndarray) -> float:
        """Calculate noise level in image"""
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        
        # Calculate difference (noise)
        noise = np.abs(gray_image.astype(np.float32) - blurred.astype(np.float32))
        
        # Normalize noise level
        noise_level = np.mean(noise) / 255.0
        
        # AI images often have very uniform noise
        noise_std = np.std(noise) / 255.0
        
        # Low variance in noise suggests AI generation
        uniformity_score = 1.0 - min(noise_std * 10, 1.0)
        
        return uniformity_score
    
    def _calculate_texture_score(self, gray_image: np.ndarray) -> float:
        """Calculate texture score using Local Binary Patterns"""
        try:
            # Compute LBP
            radius = 3
            n_points = 8 * radius
            lbp = feature.local_binary_pattern(gray_image, n_points, radius, method='uniform')
            
            # Calculate histogram
            hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            hist = hist.astype(np.float32) / hist.sum()
            
            # Calculate entropy (lower entropy = less natural texture)
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            
            # Normalize to 0-1 range (higher = more likely AI)
            max_entropy = np.log2(n_points + 2)
            score = 1.0 - (entropy / max_entropy)
            
            return score
            
        except Exception:
            return 0.5
    
    def _temporal_consistency_analysis(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyze temporal consistency between consecutive frames.
        AI-generated videos often have flickering or inconsistent frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Dictionary with temporal consistency analysis results
        """
        if len(frames) < 2:
            return {'error': 'Not enough frames for temporal analysis'}
        
        try:
            consistency_scores = []
            frame_differences = []
            flickering_scores = []
            
            # Analyze consecutive frame pairs
            for i in range(len(frames) - 1):
                frame1 = frames[i]
                frame2 = frames[i + 1]
                
                # Calculate frame difference
                diff = np.abs(frame1.astype(np.float32) - frame2.astype(np.float32))
                mean_diff = np.mean(diff)
                frame_differences.append(mean_diff)
                
                # Calculate structural similarity
                ssim_score = self._calculate_ssim(frame1, frame2)
                consistency_scores.append(ssim_score)
                
                # Detect flickering (sudden changes followed by return)
                if i > 0:
                    prev_diff = frame_differences[-2] if len(frame_differences) > 1 else mean_diff
                    flickering = abs(mean_diff - prev_diff) / (prev_diff + 1e-6)
                    flickering_scores.append(flickering)
            
            # Use neural network for temporal consistency
            nn_consistency = self._neural_temporal_analysis(frames)
            
            # Calculate statistics
            mean_consistency = float(np.mean(consistency_scores))
            consistency_variance = float(np.var(consistency_scores))
            mean_difference = float(np.mean(frame_differences))
            mean_flickering = float(np.mean(flickering_scores)) if flickering_scores else 0.0
            
            # AI videos often have unnatural consistency patterns
            # Too perfect = suspicious, too erratic = also suspicious
            naturalness_score = self._calculate_naturalness(
                mean_consistency, 
                consistency_variance, 
                mean_flickering
            )
            
            return {
                'mean_consistency': mean_consistency,
                'consistency_variance': consistency_variance,
                'mean_frame_difference': mean_difference,
                'flickering_score': mean_flickering,
                'naturalness_score': naturalness_score,
                'nn_consistency_score': nn_consistency,
                'ai_probability': 1.0 - naturalness_score,
                'frame_by_frame_consistency': consistency_scores[:20],  # First 20 for visualization
            }
            
        except Exception as e:
            logger.error(f"Temporal consistency analysis error: {e}")
            return {'error': str(e), 'ai_probability': 0.5}
    
    def _calculate_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Calculate Structural Similarity Index between two images"""
        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float32)
        
        # Constants for SSIM
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        # Calculate means
        mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Calculate variances and covariance
        sigma1_sq = cv2.GaussianBlur(gray1 ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(gray2 ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(gray1 * gray2, (11, 11), 1.5) - mu1_mu2
        
        # Calculate SSIM
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return float(np.mean(ssim_map))
    
    def _neural_temporal_analysis(self, frames: List[np.ndarray]) -> float:
        """Use neural network to analyze temporal consistency"""
        try:
            scores = []
            
            for i in range(min(len(frames) - 1, 20)):  # Analyze up to 20 frame pairs
                frame1 = self._frame_to_tensor(frames[i])
                frame2 = self._frame_to_tensor(frames[i + 1])
                
                with torch.no_grad():
                    consistency = self.temporal_net(frame1, frame2)
                    scores.append(float(consistency))
            
            return float(np.mean(scores)) if scores else 0.5
            
        except Exception as e:
            logger.error(f"Neural temporal analysis error: {e}")
            return 0.5
    
    def _frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """Convert frame to tensor for neural network"""
        frame_normalized = frame.astype(np.float32) / 255.0
        frame_tensor = torch.from_numpy(frame_normalized).permute(2, 0, 1).unsqueeze(0)
        return frame_tensor.to(self.device)
    
    def _calculate_naturalness(
        self, 
        consistency: float, 
        variance: float, 
        flickering: float
    ) -> float:
        """
        Calculate naturalness score based on temporal features.
        Natural videos have moderate consistency with natural variance.
        """
        # Perfect consistency is unnatural (too smooth)
        perfect_penalty = max(0, (consistency - 0.95) * 5)
        
        # Very low variance is unnatural
        low_variance_penalty = max(0, (0.001 - variance) * 100)
        
        # High flickering is unnatural
        flickering_penalty = flickering * 2
        
        # Combined naturalness score
        naturalness = 1.0 - min(1.0, perfect_penalty + low_variance_penalty + flickering_penalty)
        
        return max(0.0, min(1.0, naturalness))
    
    def _motion_analysis(
        self, 
        frames: List[np.ndarray], 
        video_path: str
    ) -> Dict[str, Any]:
        """
        Analyze motion patterns in video.
        AI videos often have unnatural motion patterns.
        
        Args:
            frames: List of video frames
            video_path: Path to video file
            
        Returns:
            Dictionary with motion analysis results
        """
        try:
            # Calculate optical flow between frames
            flow_magnitudes = []
            flow_directions = []
            motion_consistency = []
            
            for i in range(len(frames) - 1):
                # Convert to grayscale
                gray1 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
                gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY)
                
                # Calculate optical flow
                flow = cv2.calcOpticalFlowFarneback(
                    gray1, gray2, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                
                # Calculate magnitude and direction
                magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                
                flow_magnitudes.append(float(np.mean(magnitude)))
                flow_directions.append(float(np.mean(angle)))
                
                # Calculate motion consistency (how uniform the motion is)
                if len(flow_magnitudes) > 1:
                    consistency = 1.0 - abs(flow_magnitudes[-1] - flow_magnitudes[-2]) / (flow_magnitudes[-2] + 1e-6)
                    motion_consistency.append(max(0, min(1, consistency)))
            
            # Analyze motion patterns
            motion_stats = self._analyze_motion_patterns(flow_magnitudes, flow_directions)
            
            # Detect unnatural motion
            unnatural_motion_score = self._detect_unnatural_motion(
                flow_magnitudes, 
                motion_consistency
            )
            
            return {
                'mean_motion': float(np.mean(flow_magnitudes)) if flow_magnitudes else 0,
                'motion_variance': float(np.var(flow_magnitudes)) if flow_magnitudes else 0,
                'motion_consistency': float(np.mean(motion_consistency)) if motion_consistency else 0,
                'direction_variance': float(np.var(flow_directions)) if flow_directions else 0,
                'unnatural_motion_score': unnatural_motion_score,
                'motion_pattern_analysis': motion_stats,
                'ai_probability': unnatural_motion_score,
            }
            
        except Exception as e:
            logger.error(f"Motion analysis error: {e}")
            return {'error': str(e), 'ai_probability': 0.5}
    
    def _analyze_motion_patterns(
        self, 
        magnitudes: List[float], 
        directions: List[float]
    ) -> Dict[str, Any]:
        """Analyze motion patterns for anomalies"""
        if not magnitudes:
            return {}
        
        magnitudes_array = np.array(magnitudes)
        directions_array = np.array(directions)
        
        # Check for sudden motion changes
        magnitude_diffs = np.abs(np.diff(magnitudes_array))
        sudden_changes = np.sum(magnitude_diffs > np.mean(magnitudes_array) * 2)
        
        # Check for motion periodicity (unnatural repetition)
        if len(magnitudes) > 10:
            fft_result = np.abs(fft(magnitudes_array - np.mean(magnitudes_array)))
            peak_frequency = np.argmax(fft_result[1:len(fft_result)//2]) + 1
            periodicity_strength = fft_result[peak_frequency] / np.sum(fft_result)
        else:
            periodicity_strength = 0.0
        
        return {
            'sudden_motion_changes': int(sudden_changes),
            'periodicity_strength': float(periodicity_strength),
            'motion_range': float(np.max(magnitudes_array) - np.min(magnitudes_array)),
            'motion_smoothness': float(1.0 - np.mean(magnitude_diffs) / (np.mean(magnitudes_array) + 1e-6)),
        }
    
    def _detect_unnatural_motion(
        self, 
        magnitudes: List[float], 
        consistency: List[float]
    ) -> float:
        """Detect unnatural motion patterns indicative of AI generation"""
        if not magnitudes:
            return 0.5
        
        score = 0.0
        
        # Very uniform motion is suspicious
        magnitude_std = np.std(magnitudes)
        if magnitude_std < 0.5:
            score += 0.3
        
        # Very high consistency is suspicious
        if consistency:
            mean_consistency = np.mean(consistency)
            if mean_consistency > 0.98:
                score += 0.3
        
        # Check for jerky motion (sudden changes)
        diffs = np.abs(np.diff(magnitudes))
        jerky_ratio = np.sum(diffs > np.mean(magnitudes) * 3) / len(diffs)
        score += jerky_ratio * 0.4
        
        return min(1.0, score)
    
    def _forensic_analysis(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Traditional forensic analysis on video frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Dictionary with forensic analysis results
        """
        try:
            # Analyze sample of frames
            sample_frames = frames[::max(1, len(frames) // 10)]
            
            compression_artifacts = []
            noise_patterns = []
            color_consistency = []
            edge_patterns = []
            
            for frame in sample_frames:
                # Compression artifact analysis
                artifact_score = self._analyze_compression_artifacts(frame)
                compression_artifacts.append(artifact_score)
                
                # Noise pattern analysis
                noise_score = self._analyze_noise_pattern(frame)
                noise_patterns.append(noise_score)
                
                # Color consistency analysis
                color_score = self._analyze_color_consistency(frame)
                color_consistency.append(color_score)
                
                # Edge pattern analysis
                edge_score = self._analyze_edge_patterns(frame)
                edge_patterns.append(edge_score)
            
            # Calculate cross-frame consistency
            noise_consistency = float(1.0 - np.std(noise_patterns))
            color_variance = float(np.var(color_consistency))
            
            # AI probability based on forensic features
            forensic_ai_probability = self._calculate_forensic_probability(
                noise_consistency,
                color_variance,
                np.mean(compression_artifacts),
                np.mean(edge_patterns)
            )
            
            return {
                'mean_compression_artifacts': float(np.mean(compression_artifacts)),
                'noise_consistency': noise_consistency,
                'color_variance': color_variance,
                'mean_edge_score': float(np.mean(edge_patterns)),
                'per_frame_noise': noise_patterns,
                'ai_probability': forensic_ai_probability,
            }
            
        except Exception as e:
            logger.error(f"Forensic analysis error: {e}")
            return {'error': str(e), 'ai_probability': 0.5}
    
    def _analyze_compression_artifacts(self, frame: np.ndarray) -> float:
        """Analyze JPEG-like compression artifacts"""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        
        # Apply DCT
        h, w = gray.shape
        h8 = (h // 8) * 8
        w8 = (w // 8) * 8
        gray_cropped = gray[:h8, :w8]
        
        # Analyze 8x8 block boundaries
        block_diffs = []
        for i in range(0, h8 - 8, 8):
            for j in range(0, w8 - 8, 8):
                block = gray_cropped[i:i+8, j:j+8]
                next_block = gray_cropped[i:i+8, j+8:j+16] if j + 16 <= w8 else block
                
                boundary_diff = np.abs(block[:, -1] - next_block[:, 0])
                block_diffs.append(np.mean(boundary_diff))
        
        return float(np.mean(block_diffs)) / 255.0 if block_diffs else 0.0
    
    def _analyze_noise_pattern(self, frame: np.ndarray) -> float:
        """Analyze noise pattern for AI generation signs"""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        
        # Extract noise using wavelet decomposition
        import pywt
        coeffs = pywt.dwt2(gray, 'haar')
        cA, (cH, cV, cD) = coeffs
        
        # Analyze noise distribution
        noise = np.concatenate([cH.ravel(), cV.ravel(), cD.ravel()])
        
        # Check for Gaussian distribution (natural images tend to have Gaussian noise)
        _, p_value = stats.normaltest(noise[:min(5000, len(noise))])
        
        # Very high p-value suggests too-perfect Gaussian noise (synthetic)
        if p_value > 0.1:
            return 0.7 + (p_value - 0.1) * 0.3
        else:
            return p_value * 7  # Scale to 0-0.7 range
    
    def _analyze_color_consistency(self, frame: np.ndarray) -> float:
        """Analyze color channel consistency"""
        r, g, b = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
        
        # Calculate correlation between channels
        corr_rg = np.corrcoef(r.ravel(), g.ravel())[0, 1]
        corr_rb = np.corrcoef(r.ravel(), b.ravel())[0, 1]
        corr_gb = np.corrcoef(g.ravel(), b.ravel())[0, 1]
        
        # Average correlation
        mean_corr = (corr_rg + corr_rb + corr_gb) / 3
        
        return float(mean_corr)
    
    def _analyze_edge_patterns(self, frame: np.ndarray) -> float:
        """Analyze edge patterns for AI generation artifacts"""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # Detect edges
        edges = cv2.Canny(gray, 50, 150)
        
        # Edge density
        edge_density = np.sum(edges > 0) / edges.size
        
        # Edge connectivity (AI often has over-smooth edges)
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        connectivity = np.sum(dilated > 0) / (np.sum(edges > 0) + 1)
        
        # Very smooth edges suggest AI generation
        smoothness_score = 1.0 - min(1.0, connectivity / 3.0)
        
        return smoothness_score
    
    def _calculate_forensic_probability(
        self,
        noise_consistency: float,
        color_variance: float,
        compression_score: float,
        edge_score: float
    ) -> float:
        """Calculate AI probability from forensic features"""
        score = 0.0
        
        # High noise consistency suggests AI
        if noise_consistency > 0.9:
            score += 0.3
        
        # Very low color variance suggests AI
        if color_variance < 0.01:
            score += 0.2
        
        # Add compression artifact score
        score += compression_score * 0.2
        
        # Add edge score
        score += edge_score * 0.3
        
        return min(1.0, score)
    
    def _audio_analysis(
        self, 
        video_path: str, 
        metadata: VideoMetadata
    ) -> Dict[str, Any]:
        """
        Analyze audio track for synthetic patterns.
        
        Args:
            video_path: Path to video file
            metadata: Video metadata
            
        Returns:
            Dictionary with audio analysis results
        """
        if not metadata.has_audio:
            return {
                'has_audio': False,
                'ai_probability': 0.5,
                'message': 'No audio track found'
            }
        
        try:
            from moviepy.editor import VideoFileClip
            
            # Extract audio
            clip = VideoFileClip(video_path)
            audio = clip.audio
            
            if audio is None:
                clip.close()
                return {'has_audio': False, 'ai_probability': 0.5}
            
            # Get audio samples
            sample_rate = audio.fps
            duration = min(audio.duration, 30)  # Analyze first 30 seconds
            
            # Extract audio array
            audio_array = audio.to_soundarray(fps=sample_rate)
            clip.close()
            
            if len(audio_array.shape) > 1:
                audio_array = np.mean(audio_array, axis=1)  # Convert to mono
            
            # Analyze audio
            spectral_features = self._analyze_audio_spectrum(audio_array, sample_rate)
            temporal_features = self._analyze_audio_temporal(audio_array)
            
            # Check for synthetic audio markers
            synthetic_score = self._detect_synthetic_audio(
                audio_array, 
                sample_rate,
                spectral_features
            )
            
            return {
                'has_audio': True,
                'sample_rate': sample_rate,
                'duration': duration,
                'spectral_features': spectral_features,
                'temporal_features': temporal_features,
                'synthetic_score': synthetic_score,
                'ai_probability': synthetic_score,
            }
            
        except Exception as e:
            logger.error(f"Audio analysis error: {e}")
            return {'has_audio': False, 'error': str(e), 'ai_probability': 0.5}
    
    def _analyze_audio_spectrum(
        self, 
        audio: np.ndarray, 
        sample_rate: int
    ) -> Dict[str, Any]:
        """Analyze audio frequency spectrum"""
        # Compute FFT
        n = len(audio)
        fft_result = np.abs(fft(audio))[:n // 2]
        freqs = np.fft.fftfreq(n, 1 / sample_rate)[:n // 2]
        
        # Find dominant frequencies
        peak_indices = np.argsort(fft_result)[-10:]
        dominant_freqs = freqs[peak_indices]
        
        # Calculate spectral centroid
        spectral_centroid = np.sum(freqs * fft_result) / (np.sum(fft_result) + 1e-10)
        
        # Calculate spectral rolloff
        cumsum = np.cumsum(fft_result)
        rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
        spectral_rolloff = freqs[min(rolloff_idx, len(freqs) - 1)]
        
        return {
            'spectral_centroid': float(spectral_centroid),
            'spectral_rolloff': float(spectral_rolloff),
            'dominant_frequencies': dominant_freqs.tolist(),
            'frequency_range': float(np.max(freqs[fft_result > np.max(fft_result) * 0.01])),
        }
    
    def _analyze_audio_temporal(self, audio: np.ndarray) -> Dict[str, Any]:
        """Analyze temporal features of audio"""
        # Calculate RMS energy over time
        frame_length = 1024
        hop_length = 512
        
        rms_values = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i + frame_length]
            rms = np.sqrt(np.mean(frame ** 2))
            rms_values.append(rms)
        
        # Zero crossing rate
        zero_crossings = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))
        
        return {
            'mean_rms': float(np.mean(rms_values)) if rms_values else 0,
            'rms_variance': float(np.var(rms_values)) if rms_values else 0,
            'zero_crossing_rate': float(zero_crossings),
            'dynamic_range': float(np.max(rms_values) - np.min(rms_values)) if rms_values else 0,
        }
    
    def _detect_synthetic_audio(
        self, 
        audio: np.ndarray, 
        sample_rate: int,
        spectral_features: Dict
    ) -> float:
        """Detect synthetic/AI-generated audio"""
        score = 0.0
        
        # Check for unnatural frequency distribution
        spectral_centroid = spectral_features.get('spectral_centroid', 0)
        if spectral_centroid < 500 or spectral_centroid > 4000:
            score += 0.2
        
        # Check for artifacts in high frequencies
        n = len(audio)
        fft_result = np.abs(fft(audio))[:n // 2]
        freqs = np.fft.fftfreq(n, 1 / sample_rate)[:n // 2]
        
        # High frequency energy ratio
        hf_mask = freqs > 8000
        hf_energy = np.sum(fft_result[hf_mask]) / (np.sum(fft_result) + 1e-10)
        
        if hf_energy < 0.01:  # Very little high frequency content
            score += 0.3
        
        # Check for repeating patterns (loops)
        if len(audio) > sample_rate:
            autocorr = np.correlate(audio[:sample_rate], audio[:sample_rate], mode='full')
            autocorr = autocorr[len(autocorr) // 2:]
            
            # Find peaks in autocorrelation
            peaks = signal.find_peaks(autocorr, height=np.max(autocorr) * 0.5)[0]
            
            if len(peaks) > 5:  # Many repeating patterns
                score += 0.3
        
        return min(1.0, score)
    
    def _face_analysis(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyze faces in video for deepfake detection.
        
        Args:
            frames: List of video frames
            
        Returns:
            Dictionary with face analysis results
        """
        try:
            # Load face detector
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            
            face_detections = []
            face_sizes = []
            face_positions = []
            
            for i, frame in enumerate(frames[::3]):  # Sample every 3rd frame
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                
                # Detect faces
                faces = face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5, 
                    minSize=(30, 30)
                )
                
                face_detections.append(len(faces))
                
                for (x, y, w, h) in faces:
                    face_sizes.append(w * h)
                    face_positions.append((x + w // 2, y + h // 2))
            
            if not face_detections or max(face_detections) == 0:
                return {
                    'faces_detected': False,
                    'ai_probability': 0.5,
                    'message': 'No faces detected in video'
                }
            
            # Analyze face consistency
            consistency_score = self._analyze_face_consistency(
                face_detections, 
                face_sizes, 
                face_positions
            )
            
            # Analyze face quality in detected regions
            quality_scores = []
            for i, frame in enumerate(frames[::5]):
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                
                for (x, y, w, h) in faces[:1]:  # Analyze first face
                    face_region = gray[y:y+h, x:x+w]
                    quality = self._analyze_face_quality(face_region)
                    quality_scores.append(quality)
            
            mean_quality = float(np.mean(quality_scores)) if quality_scores else 0.5
            
            return {
                'faces_detected': True,
                'total_faces_found': int(np.sum(face_detections)),
                'max_faces_per_frame': int(np.max(face_detections)),
                'face_consistency_score': consistency_score,
                'face_quality_score': mean_quality,
                'ai_probability': 1.0 - (consistency_score + mean_quality) / 2,
            }
            
        except Exception as e:
            logger.error(f"Face analysis error: {e}")
            return {'faces_detected': False, 'error': str(e), 'ai_probability': 0.5}
    
    def _analyze_face_consistency(
        self,
        detections: List[int],
        sizes: List[int],
        positions: List[Tuple[int, int]]
    ) -> float:
        """Analyze face detection consistency across frames"""
        if not detections:
            return 0.5
        
        # Detection consistency
        detection_consistency = 1.0 - np.std(detections) / (np.mean(detections) + 1e-6)
        
        # Size consistency
        size_consistency = 1.0 if not sizes else 1.0 - np.std(sizes) / (np.mean(sizes) + 1e-6)
        
        # Position consistency (faces shouldn't jump around)
        if len(positions) > 1:
            position_diffs = []
            for i in range(1, len(positions)):
                diff = np.sqrt(
                    (positions[i][0] - positions[i-1][0]) ** 2 + 
                    (positions[i][1] - positions[i-1][1]) ** 2
                )
                position_diffs.append(diff)
            position_consistency = 1.0 - min(1.0, np.mean(position_diffs) / 50.0)
        else:
            position_consistency = 1.0
        
        return (detection_consistency + size_consistency + position_consistency) / 3
    
    def _analyze_face_quality(self, face_region: np.ndarray) -> float:
        """Analyze quality of face region"""
        if face_region.size == 0:
            return 0.5
        
        # Resize for consistent analysis
        face_resized = cv2.resize(face_region, (64, 64))
        
        # Check blur level
        laplacian_var = cv2.Laplacian(face_resized, cv2.CV_64F).var()
        blur_score = min(1.0, laplacian_var / 500.0)
        
        # Check noise level
        denoised = cv2.GaussianBlur(face_resized, (5, 5), 0)
        noise = np.abs(face_resized.astype(np.float32) - denoised.astype(np.float32))
        noise_score = 1.0 - np.mean(noise) / 50.0
        
        # Check symmetry (faces should be roughly symmetric)
        left_half = face_resized[:, :32]
        right_half = cv2.flip(face_resized[:, 32:], 1)
        symmetry = 1.0 - np.mean(np.abs(left_half.astype(np.float32) - right_half.astype(np.float32))) / 128.0
        
        return (blur_score + noise_score + symmetry) / 3
    
    def _combine_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Combine all analysis results into final verdict.
        
        Args:
            results: Dictionary containing all analysis results
            
        Returns:
            Final combined results with overall verdict
        """
        # Extract AI probabilities from each analysis
        probabilities = {}
        
        # Deep learning
        if 'deep_learning' in results and 'ai_probability' in results['deep_learning']:
            probabilities['deep_learning'] = results['deep_learning']['ai_probability']
        else:
            probabilities['deep_learning'] = 0.5
        
        # Temporal consistency
        if 'temporal_consistency' in results and 'ai_probability' in results['temporal_consistency']:
            probabilities['temporal_consistency'] = results['temporal_consistency']['ai_probability']
        else:
            probabilities['temporal_consistency'] = 0.5
        
        # Motion analysis
        if 'motion_analysis' in results and 'ai_probability' in results['motion_analysis']:
            probabilities['motion_analysis'] = results['motion_analysis']['ai_probability']
        else:
            probabilities['motion_analysis'] = 0.5
        
        # Forensic analysis
        if 'forensic_analysis' in results and 'ai_probability' in results['forensic_analysis']:
            probabilities['forensic_analysis'] = results['forensic_analysis']['ai_probability']
        else:
            probabilities['forensic_analysis'] = 0.5
        
        # Audio analysis
        if 'audio_analysis' in results and 'ai_probability' in results['audio_analysis']:
            probabilities['audio_analysis'] = results['audio_analysis']['ai_probability']
        else:
            probabilities['audio_analysis'] = 0.5
        
        # Face analysis (additional weight for videos with faces)
        face_probability = 0.5
        has_faces = False
        if 'face_analysis' in results:
            if results['face_analysis'].get('faces_detected', False):
                has_faces = True
                face_probability = results['face_analysis'].get('ai_probability', 0.5)
        
        # Calculate weighted average
        weights = self.analysis_weights.copy()
        
        # Adjust weights if faces detected
        if has_faces:
            weights['deep_learning'] = 0.25
            weights['temporal_consistency'] = 0.20
            weights['motion_analysis'] = 0.15
            weights['forensic_analysis'] = 0.10
            weights['audio_analysis'] = 0.10
            weights['face_analysis'] = 0.20
            probabilities['face_analysis'] = face_probability
        
        # Calculate weighted score
        total_weight = sum(weights.values())
        weighted_score = sum(
            probabilities.get(key, 0.5) * weight 
            for key, weight in weights.items()
        ) / total_weight
        
        # Determine verdict
        if weighted_score >= 0.7:
            verdict = 'ai_generated'
            is_ai = True
        elif weighted_score >= 0.5:
            verdict = 'likely_ai_generated'
            is_ai = True
        elif weighted_score >= 0.3:
            verdict = 'uncertain'
            is_ai = False
        else:
            verdict = 'human_created'
            is_ai = False
        
        # Confidence level
        confidence = abs(weighted_score - 0.5) * 2  # 0 to 1 scale
        
        return {
            'is_ai_generated': is_ai,
            'confidence_score': float(weighted_score),
            'confidence_level': float(confidence),
            'verdict': verdict,
            'individual_scores': probabilities,
            'weights_used': weights,
            'detailed_results': results,
        }


# Singleton instance
_video_detector_instance = None


def get_video_detector() -> VideoDetector:
    """Get singleton instance of VideoDetector"""
    global _video_detector_instance
    if _video_detector_instance is None:
        _video_detector_instance = VideoDetector()
    return _video_detector_instance