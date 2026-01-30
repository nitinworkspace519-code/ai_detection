import torch
import numpy as np
from PIL import Image, ImageFilter
import cv2
from skimage import feature, filters
from scipy import fftpack
import logging
from django.conf import settings

from .model_loader import model_loader

logger = logging.getLogger(__name__)


class ImageDetector:
    """Main class for AI image detection"""
    
    def __init__(self):
        self.models = model_loader.get_models()
        self.device = self.models['device']
        
    def analyze_image(self, image_path):
        """Comprehensive image analysis"""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            # Multiple analysis methods
            results = {
                'deep_learning': self._deep_learning_analysis(image),
                'forensic': self._forensic_analysis(image_path),
                'metadata': self._metadata_analysis(image_path),
                'frequency': self._frequency_analysis(image_path),
                'noise': self._noise_analysis(image_path),
            }
            
            # Combine results
            final_result = self._combine_results(results)
            
            return final_result
            
        except Exception as e:
            logger.error(f"Error analyzing image: {e}")
            raise
    
    def _deep_learning_analysis(self, image):
        """Deep learning based analysis"""
        # Transform image
        transformed = self.models['transform'](image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Get predictions
            output = self.models['image_model'](transformed)
            probabilities = torch.softmax(output, dim=1)
            
            # Get features
            features = self.models['feature_extractor'](transformed)
            features = features.squeeze().cpu().numpy()
            
            # Forensic analysis
            forensic_output = self.models['forensic_model'](transformed)
            forensic_features = forensic_output.squeeze().cpu().numpy()
        
        return {
            'ai_probability': float(probabilities[0][1]),
            'human_probability': float(probabilities[0][0]),
            'features': features.tolist(),
            'forensic_features': forensic_features.tolist(),
            'prediction': 'ai' if probabilities[0][1] > 0.5 else 'human'
        }
    
    def _forensic_analysis(self, image_path):
        """Traditional forensic analysis"""
        img = cv2.imread(str(image_path))
        if img is None:
            return {}
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Error Level Analysis (ELA)
        ela_result = self._error_level_analysis(img)
        
        # Noise variance analysis
        noise_variance = self._calculate_noise_variance(img_gray)
        
        # JPEG quantization artifacts
        jpeg_artifacts = self._detect_jpeg_artifacts(img)
        
        # Color filter array analysis
        cfa_artifacts = self._cfa_analysis(img)
        
        return {
            'ela_score': ela_result['score'],
            'noise_variance': float(noise_variance),
            'jpeg_quality': jpeg_artifacts['quality'],
            'cfa_consistency': cfa_artifacts['consistency'],
            'has_compression_artifacts': jpeg_artifacts['has_artifacts']
        }
    
    def _error_level_analysis(self, image):
        """Error Level Analysis for detecting edits"""
        try:
            # Save at different quality levels
            temp_path = settings.MEDIA_ROOT / 'temp_ela.jpg'
            cv2.imwrite(str(temp_path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            resaved = cv2.imread(str(temp_path))
            
            # Calculate difference
            if resaved is not None:
                diff = cv2.absdiff(image, resaved)
                mean_diff = np.mean(diff)
                max_diff = np.max(diff)
                
                # Clean up
                import os
                os.remove(temp_path)
                
                return {
                    'score': float(mean_diff),
                    'max_difference': float(max_diff),
                    'interpretation': 'High ELA score suggests possible editing'
                }
        except:
            pass
        return {'score': 0, 'max_difference': 0, 'interpretation': 'Analysis failed'}
    
    def _calculate_noise_variance(self, gray_image):
        """Calculate noise variance in image"""
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        
        # Calculate difference (noise)
        noise = gray_image.astype(np.float32) - blurred.astype(np.float32)
        
        # Calculate variance
        variance = np.var(noise)
        return variance
    
    def _detect_jpeg_artifacts(self, image):
        """Detect JPEG compression artifacts"""
        # Convert to YUV color space
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        y_channel = yuv[:, :, 0]
        
        # Apply DCT
        dct = fftpack.dct(fftpack.dct(y_channel.T, norm='ortho').T, norm='ortho')
        
        # Analyze high-frequency components
        hf_energy = np.sum(np.abs(dct[-8:, -8:]))
        total_energy = np.sum(np.abs(dct))
        hf_ratio = hf_energy / total_energy if total_energy > 0 else 0
        
        return {
            'quality': 1 - hf_ratio,
            'has_artifacts': hf_ratio < 0.01,
            'hf_energy': float(hf_energy)
        }
    
    def _cfa_analysis(self, image):
        """Color Filter Array analysis for camera identification"""
        # Split channels
        b, g, r = cv2.split(image)
        
        # Calculate correlations between channels
        corr_rg = np.corrcoef(r.flatten(), g.flatten())[0, 1]
        corr_bg = np.corrcoef(b.flatten(), g.flatten())[0, 1]
        corr_rb = np.corrcoef(r.flatten(), b.flatten())[0, 1]
        
        consistency = (corr_rg + corr_bg + corr_rb) / 3
        
        return {
            'rg_correlation': float(corr_rg),
            'bg_correlation': float(corr_bg),
            'rb_correlation': float(corr_rb),
            'consistency': float(consistency)
        }
    
    def _metadata_analysis(self, image_path):
        """Analyze image metadata"""
        from PIL import Image
        import piexif
        
        try:
            img = Image.open(image_path)
            exif_data = img._getexif() or {}
            
            metadata = {
                'has_exif': len(exif_data) > 0,
                'software': exif_data.get(305, 'Unknown'),
                'camera_model': exif_data.get(272, 'Unknown'),
                'creation_date': exif_data.get(306, 'Unknown'),
                'gps_data': bool(exif_data.get(34853)),
            }
            
            # Check for AI generation markers
            metadata['suspicious_software'] = any(
                marker in str(metadata['software']).lower() 
                for marker in ['midjourney', 'dall-e', 'stable diffusion', 'photoshop']
            )
            
            return metadata
            
        except Exception as e:
            logger.warning(f"Metadata analysis failed: {e}")
            return {'has_exif': False, 'error': str(e)}
    
    def _frequency_analysis(self, image_path):
        """Frequency domain analysis"""
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {}
        
        # Apply FFT
        f = np.fft.fft2(img)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        
        # Analyze spectrum
        center_energy = np.sum(magnitude_spectrum[112:144, 112:144])  # Center region
        edge_energy = np.sum(magnitude_spectrum) - center_energy
        
        return {
            'center_energy': float(center_energy),
            'edge_energy': float(edge_energy),
            'energy_ratio': float(center_energy / edge_energy if edge_energy > 0 else 0)
        }
    
    def _noise_analysis(self, image_path):
        """Noise pattern analysis"""
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {}
        
        # Calculate noise pattern using wavelet transform
        import pywt
        
        # Wavelet decomposition
        coeffs = pywt.dwt2(img, 'haar')
        cA, (cH, cV, cD) = coeffs
        
        # Analyze detail coefficients (noise)
        h_var = np.var(cH)
        v_var = np.var(cV)
        d_var = np.var(cD)
        
        # Noise consistency
        total_var = h_var + v_var + d_var
        h_ratio = h_var / total_var if total_var > 0 else 0
        v_ratio = v_var / total_var if total_var > 0 else 0
        d_ratio = d_var / total_var if total_var > 0 else 0
        
        return {
            'horizontal_variance': float(h_var),
            'vertical_variance': float(v_var),
            'diagonal_variance': float(d_var),
            'noise_consistency': float(np.std([h_ratio, v_ratio, d_ratio])),
            'total_noise': float(total_var)
        }
    
    def _combine_results(self, results):
        """Combine all analysis results"""
        weights = {
            'deep_learning': 0.4,
            'forensic': 0.3,
            'frequency': 0.15,
            'noise': 0.1,
            'metadata': 0.05,
        }
        
        # Deep learning score
        dl_score = results['deep_learning']['ai_probability']
        
        # Forensic indicators
        forensic_score = 0
        forensic_data = results['forensic']
        if forensic_data.get('ela_score', 0) > 10:
            forensic_score += 0.2
        if forensic_data.get('has_compression_artifacts', False):
            forensic_score += 0.1
        if forensic_data.get('cfa_consistency', 1) < 0.8:
            forensic_score += 0.1
        
        # Frequency analysis
        freq_score = 0
        freq_data = results['frequency']
        if freq_data.get('energy_ratio', 0) > 2.0:  # Unnatural frequency distribution
            freq_score += 0.2
        
        # Noise analysis
        noise_score = 0
        noise_data = results['noise']
        if noise_data.get('noise_consistency', 0) < 0.1:  # Too consistent noise
            noise_score += 0.1
        
        # Metadata analysis
        metadata_score = 0
        if results['metadata'].get('suspicious_software', False):
            metadata_score += 0.1
        
        # Calculate weighted score
        total_score = (
            dl_score * weights['deep_learning'] +
            forensic_score * weights['forensic'] +
            freq_score * weights['frequency'] +
            noise_score * weights['noise'] +
            metadata_score * weights['metadata']
        )
        
        # Adjust based on confidence
        confidence = min(1.0, total_score * 1.2)  # Scale to 0-1
        
        return {
            'is_ai_generated': confidence > 0.5,
            'confidence_score': confidence,
            'detailed_scores': {
                'deep_learning': dl_score,
                'forensic': forensic_score,
                'frequency': freq_score,
                'noise': noise_score,
                'metadata': metadata_score,
            },
            'raw_results': results
        } 