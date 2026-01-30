"""
File Handlers Module
====================

This module provides comprehensive file handling utilities for the AI Detection system.
Handles file uploads, validation, processing, and metadata extraction.

Features:
---------
- File validation (type, size, format)
- Image processing and thumbnail generation
- Video frame extraction
- Metadata extraction (EXIF, video metadata)
- Secure file storage
- Temporary file management

Usage:
------
    from detection.utils.file_handlers import FileHandler, validate_file
    
    handler = FileHandler()
    
    # Validate uploaded file
    is_valid, error = handler.validate_uploaded_file(uploaded_file)
    
    # Process and save file
    file_info = handler.process_uploaded_file(uploaded_file)
    
    # Generate thumbnail
    thumbnail_path = handler.generate_thumbnail(image_path)

Author: AI Detection System
Version: 1.0.0
"""

import os
import io
import uuid
import hashlib
import logging
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union, BinaryIO
from dataclasses import dataclass, field
from datetime import datetime
import mimetypes
import warnings

import numpy as np
import cv2
from PIL import Image, ExifTags
from django.conf import settings
from django.core.files.uploadedfile import UploadedFile, InMemoryUploadedFile
from django.core.files.storage import default_storage

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
# =============================================================================

# Supported file formats
ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.tif']
ALLOWED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv', '.m4v']

# MIME types
IMAGE_MIME_TYPES = [
    'image/jpeg', 'image/png', 'image/gif', 'image/bmp',
    'image/webp', 'image/tiff', 'image/x-icon'
]
VIDEO_MIME_TYPES = [
    'video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska',
    'video/webm', 'video/x-flv', 'video/x-ms-wmv', 'video/x-m4v'
]

# Default size limits
DEFAULT_MAX_IMAGE_SIZE = 50 * 1024 * 1024  # 50 MB
DEFAULT_MAX_VIDEO_SIZE = 500 * 1024 * 1024  # 500 MB
DEFAULT_THUMBNAIL_SIZE = (300, 300)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class FileInfo:
    """Container for file information"""
    original_filename: str
    saved_filename: str
    file_path: str
    file_type: str  # 'image' or 'video'
    mime_type: str
    file_size: int
    file_hash: str
    width: Optional[int] = None
    height: Optional[int] = None
    duration: Optional[float] = None  # For videos
    fps: Optional[float] = None  # For videos
    frame_count: Optional[int] = None  # For videos
    thumbnail_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ValidationResult:
    """Container for file validation result"""
    is_valid: bool
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    file_type: Optional[str] = None
    mime_type: Optional[str] = None
    file_size: int = 0


# =============================================================================
# FILE VALIDATOR CLASS
# =============================================================================

class FileValidator:
    """
    Validates uploaded files for security and compatibility.
    
    Performs:
    - Extension validation
    - MIME type validation
    - File size validation
    - Magic number validation
    - Content validation
    """
    
    def __init__(
        self,
        max_image_size: int = DEFAULT_MAX_IMAGE_SIZE,
        max_video_size: int = DEFAULT_MAX_VIDEO_SIZE,
        allowed_image_extensions: List[str] = None,
        allowed_video_extensions: List[str] = None
    ):
        self.max_image_size = max_image_size
        self.max_video_size = max_video_size
        self.allowed_image_extensions = allowed_image_extensions or ALLOWED_IMAGE_EXTENSIONS
        self.allowed_video_extensions = allowed_video_extensions or ALLOWED_VIDEO_EXTENSIONS
        
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Magic numbers for file type detection
        self.magic_numbers = {
            b'\xff\xd8\xff': 'image/jpeg',
            b'\x89PNG\r\n\x1a\n': 'image/png',
            b'GIF87a': 'image/gif',
            b'GIF89a': 'image/gif',
            b'BM': 'image/bmp',
            b'RIFF': 'image/webp',  # Partial check
            b'\x00\x00\x00': 'video/mp4',  # Partial check for ftyp
            b'\x1a\x45\xdf\xa3': 'video/webm',
        }
    
    def validate(
        self,
        file: Union[UploadedFile, str, Path, BinaryIO],
        expected_type: str = None
    ) -> ValidationResult:
        """
        Validate a file.
        
        Args:
            file: File to validate (UploadedFile, path, or file object)
            expected_type: Expected file type ('image' or 'video')
        
        Returns:
            ValidationResult with validation status and details
        """
        result = ValidationResult(is_valid=True)
        
        try:
            # Get file info
            if isinstance(file, (str, Path)):
                file_path = Path(file)
                if not file_path.exists():
                    return ValidationResult(
                        is_valid=False,
                        error_message=f"File not found: {file_path}"
                    )
                filename = file_path.name
                file_size = file_path.stat().st_size
                file_content = open(file_path, 'rb')
                should_close = True
            elif isinstance(file, UploadedFile):
                filename = file.name
                file_size = file.size
                file_content = file
                should_close = False
            else:
                filename = getattr(file, 'name', 'unknown')
                file.seek(0, 2)
                file_size = file.tell()
                file.seek(0)
                file_content = file
                should_close = False
            
            result.file_size = file_size
            
            # Validate extension
            ext = Path(filename).suffix.lower()
            
            if ext in self.allowed_image_extensions:
                result.file_type = 'image'
            elif ext in self.allowed_video_extensions:
                result.file_type = 'video'
            else:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Unsupported file extension: {ext}"
                )
            
            # Check expected type
            if expected_type and result.file_type != expected_type:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Expected {expected_type}, got {result.file_type}"
                )
            
            # Validate file size
            max_size = self.max_image_size if result.file_type == 'image' else self.max_video_size
            if file_size > max_size:
                size_mb = file_size / (1024 * 1024)
                max_mb = max_size / (1024 * 1024)
                return ValidationResult(
                    is_valid=False,
                    error_message=f"File too large: {size_mb:.1f}MB (max: {max_mb:.0f}MB)"
                )
            
            if file_size == 0:
                return ValidationResult(
                    is_valid=False,
                    error_message="File is empty"
                )
            
            # Read file header for magic number check
            if hasattr(file_content, 'seek'):
                file_content.seek(0)
            header = file_content.read(16)
            if hasattr(file_content, 'seek'):
                file_content.seek(0)
            
            # Detect MIME type from magic number
            detected_mime = self._detect_mime_from_magic(header)
            if detected_mime:
                result.mime_type = detected_mime
            else:
                # Fallback to mimetypes library
                result.mime_type = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
            
            # Validate content (try to load)
            if result.file_type == 'image':
                content_valid, content_error = self._validate_image_content(file_content)
            else:
                content_valid, content_error = self._validate_video_content(file_content)
            
            if not content_valid:
                result.warnings.append(f"Content validation warning: {content_error}")
            
            # Close file if we opened it
            if should_close:
                file_content.close()
            
            return result
            
        except Exception as e:
            self.logger.error(f"Validation error: {e}")
            return ValidationResult(
                is_valid=False,
                error_message=f"Validation error: {str(e)}"
            )
    
    def _detect_mime_from_magic(self, header: bytes) -> Optional[str]:
        """Detect MIME type from file magic number"""
        for magic, mime in self.magic_numbers.items():
            if header.startswith(magic):
                return mime
        return None
    
    def _validate_image_content(self, file: BinaryIO) -> Tuple[bool, Optional[str]]:
        """Validate image content by attempting to load it"""
        try:
            if hasattr(file, 'seek'):
                file.seek(0)
            
            img = Image.open(file)
            img.verify()  # Verify image integrity
            
            if hasattr(file, 'seek'):
                file.seek(0)
            
            return True, None
            
        except Exception as e:
            return False, str(e)
    
    def _validate_video_content(self, file: BinaryIO) -> Tuple[bool, Optional[str]]:
        """Validate video content by attempting to read it"""
        try:
            # Save to temp file if needed
            if isinstance(file, (InMemoryUploadedFile, io.BytesIO)):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.tmp') as tmp:
                    if hasattr(file, 'seek'):
                        file.seek(0)
                    shutil.copyfileobj(file, tmp)
                    tmp_path = tmp.name
                
                cap = cv2.VideoCapture(tmp_path)
                is_valid = cap.isOpened()
                cap.release()
                os.unlink(tmp_path)
                
                if hasattr(file, 'seek'):
                    file.seek(0)
                
                return is_valid, None if is_valid else "Cannot open video file"
            else:
                # File path
                if hasattr(file, 'name'):
                    cap = cv2.VideoCapture(file.name)
                    is_valid = cap.isOpened()
                    cap.release()
                    return is_valid, None if is_valid else "Cannot open video file"
            
            return True, None
            
        except Exception as e:
            return False, str(e)


# =============================================================================
# IMAGE HANDLER CLASS
# =============================================================================

class ImageHandler:
    """
    Handles image file operations.
    
    Features:
    - Image loading and saving
    - Thumbnail generation
    - EXIF metadata extraction
    - Image resizing and conversion
    """
    
    def __init__(
        self,
        thumbnail_size: Tuple[int, int] = DEFAULT_THUMBNAIL_SIZE,
        jpeg_quality: int = 85
    ):
        self.thumbnail_size = thumbnail_size
        self.jpeg_quality = jpeg_quality
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def load_image(
        self,
        file: Union[str, Path, BinaryIO, UploadedFile]
    ) -> Tuple[np.ndarray, Image.Image]:
        """
        Load image and return both OpenCV and PIL formats.
        
        Args:
            file: Image file (path or file object)
        
        Returns:
            Tuple of (OpenCV image, PIL image)
        """
        try:
            if isinstance(file, (str, Path)):
                # Load from path
                cv_image = cv2.imread(str(file))
                pil_image = Image.open(file)
            else:
                # Load from file object
                if hasattr(file, 'seek'):
                    file.seek(0)
                
                # Read content
                content = file.read()
                if hasattr(file, 'seek'):
                    file.seek(0)
                
                # Load with PIL
                pil_image = Image.open(io.BytesIO(content))
                
                # Convert to OpenCV format
                if pil_image.mode == 'RGB':
                    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                elif pil_image.mode == 'RGBA':
                    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGBA2BGRA)
                elif pil_image.mode == 'L':
                    cv_image = np.array(pil_image)
                else:
                    pil_image = pil_image.convert('RGB')
                    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            return cv_image, pil_image
            
        except Exception as e:
            self.logger.error(f"Error loading image: {e}")
            raise
    
    def generate_thumbnail(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        output_path: Optional[Union[str, Path]] = None,
        size: Tuple[int, int] = None
    ) -> str:
        """
        Generate thumbnail from image.
        
        Args:
            image: Source image
            output_path: Path to save thumbnail (optional)
            size: Thumbnail size (optional)
        
        Returns:
            Path to saved thumbnail
        """
        size = size or self.thumbnail_size
        
        try:
            # Load image if path provided
            if isinstance(image, (str, Path)):
                pil_image = Image.open(image)
            elif isinstance(image, np.ndarray):
                if len(image.shape) == 3 and image.shape[2] == 3:
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                else:
                    pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            # Convert to RGB if necessary
            if pil_image.mode not in ('RGB', 'L'):
                pil_image = pil_image.convert('RGB')
            
            # Create thumbnail (maintains aspect ratio)
            pil_image.thumbnail(size, Image.Resampling.LANCZOS)
            
            # Generate output path if not provided
            if output_path is None:
                output_dir = Path(settings.MEDIA_ROOT) / 'thumbnails'
                output_dir.mkdir(parents=True, exist_ok=True)
                output_path = output_dir / f"thumb_{uuid.uuid4().hex}.jpg"
            
            # Save thumbnail
            pil_image.save(str(output_path), 'JPEG', quality=self.jpeg_quality)
            
            return str(output_path)
            
        except Exception as e:
            self.logger.error(f"Error generating thumbnail: {e}")
            raise
    
    def get_image_metadata(
        self,
        image: Union[str, Path, Image.Image]
    ) -> Dict[str, Any]:
        """
        Extract metadata from image.
        
        Args:
            image: Image file or PIL Image
        
        Returns:
            Dictionary containing metadata
        """
        metadata = {
            'width': None,
            'height': None,
            'format': None,
            'mode': None,
            'has_exif': False,
            'exif': {},
            'camera': None,
            'software': None,
            'datetime': None,
            'gps': None,
        }
        
        try:
            # Load image if path
            if isinstance(image, (str, Path)):
                pil_image = Image.open(image)
            else:
                pil_image = image
            
            # Basic info
            metadata['width'] = pil_image.width
            metadata['height'] = pil_image.height
            metadata['format'] = pil_image.format
            metadata['mode'] = pil_image.mode
            
            # EXIF data
            try:
                exif = pil_image._getexif()
                if exif:
                    metadata['has_exif'] = True
                    
                    for tag_id, value in exif.items():
                        tag = ExifTags.TAGS.get(tag_id, tag_id)
                        
                        # Handle bytes
                        if isinstance(value, bytes):
                            try:
                                value = value.decode('utf-8', errors='ignore')
                            except:
                                value = str(value)
                        
                        metadata['exif'][tag] = value
                        
                        # Extract specific fields
                        if tag == 'Make':
                            metadata['camera'] = value
                        elif tag == 'Model':
                            if metadata['camera']:
                                metadata['camera'] += f" {value}"
                            else:
                                metadata['camera'] = value
                        elif tag == 'Software':
                            metadata['software'] = value
                        elif tag == 'DateTime':
                            metadata['datetime'] = value
                        elif tag == 'GPSInfo':
                            metadata['gps'] = value
            except Exception:
                pass
            
            return metadata
            
        except Exception as e:
            self.logger.error(f"Error extracting metadata: {e}")
            return metadata
    
    def resize_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        size: Tuple[int, int],
        maintain_aspect: bool = True
    ) -> np.ndarray:
        """
        Resize image.
        
        Args:
            image: Source image
            size: Target size (width, height)
            maintain_aspect: Whether to maintain aspect ratio
        
        Returns:
            Resized image as numpy array
        """
        # Load image
        if isinstance(image, (str, Path)):
            cv_image = cv2.imread(str(image))
        elif isinstance(image, Image.Image):
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            cv_image = image
        
        if maintain_aspect:
            h, w = cv_image.shape[:2]
            target_w, target_h = size
            
            # Calculate scaling factor
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            resized = cv2.resize(cv_image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            resized = cv2.resize(cv_image, size, interpolation=cv2.INTER_LANCZOS4)
        
        return resized


# =============================================================================
# VIDEO HANDLER CLASS
# =============================================================================

class VideoHandler:
    """
    Handles video file operations.
    
    Features:
    - Video metadata extraction
    - Frame extraction
    - Thumbnail generation from video
    - Video validation
    """
    
    def __init__(
        self,
        thumbnail_size: Tuple[int, int] = DEFAULT_THUMBNAIL_SIZE,
        max_frames: int = 100
    ):
        self.thumbnail_size = thumbnail_size
        self.max_frames = max_frames
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def get_video_metadata(
        self,
        video: Union[str, Path, UploadedFile]
    ) -> Dict[str, Any]:
        """
        Extract metadata from video.
        
        Args:
            video: Video file path or uploaded file
        
        Returns:
            Dictionary containing video metadata
        """
        metadata = {
            'width': None,
            'height': None,
            'fps': None,
            'frame_count': None,
            'duration': None,
            'codec': None,
            'has_audio': False,
        }
        
        try:
            # Handle uploaded file
            if isinstance(video, UploadedFile):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.tmp') as tmp:
                    for chunk in video.chunks():
                        tmp.write(chunk)
                    tmp_path = tmp.name
                video.seek(0)
                video_path = tmp_path
                cleanup = True
            else:
                video_path = str(video)
                cleanup = False
            
            # Open video
            cap = cv2.VideoCapture(video_path)
            
            if cap.isOpened():
                metadata['width'] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                metadata['height'] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                metadata['fps'] = cap.get(cv2.CAP_PROP_FPS)
                metadata['frame_count'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                if metadata['fps'] > 0 and metadata['frame_count'] > 0:
                    metadata['duration'] = metadata['frame_count'] / metadata['fps']
                
                # Get codec
                fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
                metadata['codec'] = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
                
                cap.release()
            
            # Check for audio (requires moviepy)
            try:
                from moviepy.editor import VideoFileClip
                clip = VideoFileClip(video_path)
                metadata['has_audio'] = clip.audio is not None
                clip.close()
            except ImportError:
                pass
            except Exception:
                pass
            
            # Cleanup temp file
            if cleanup:
                os.unlink(tmp_path)
            
            return metadata
            
        except Exception as e:
            self.logger.error(f"Error extracting video metadata: {e}")
            return metadata
    
    def extract_frames(
        self,
        video: Union[str, Path, UploadedFile],
        num_frames: int = None,
        frame_size: Tuple[int, int] = None
    ) -> List[np.ndarray]:
        """
        Extract frames from video.
        
        Args:
            video: Video file
            num_frames: Number of frames to extract
            frame_size: Size to resize frames to
        
        Returns:
            List of frames as numpy arrays
        """
        num_frames = num_frames or self.max_frames
        frames = []
        
        try:
            # Handle uploaded file
            if isinstance(video, UploadedFile):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.tmp') as tmp:
                    for chunk in video.chunks():
                        tmp.write(chunk)
                    tmp_path = tmp.name
                video.seek(0)
                video_path = tmp_path
                cleanup = True
            else:
                video_path = str(video)
                cleanup = False
            
            # Open video
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise ValueError("Cannot open video file")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                raise ValueError("Video has no frames")
            
            # Calculate frame interval
            interval = max(1, total_frames // num_frames)
            
            frame_idx = 0
            extracted = 0
            
            while cap.isOpened() and extracted < num_frames:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                if frame_idx % interval == 0:
                    # Resize if specified
                    if frame_size:
                        frame = cv2.resize(frame, frame_size)
                    
                    frames.append(frame)
                    extracted += 1
                
                frame_idx += 1
            
            cap.release()
            
            # Cleanup
            if cleanup:
                os.unlink(tmp_path)
            
            return frames
            
        except Exception as e:
            self.logger.error(f"Error extracting frames: {e}")
            raise
    
    def generate_thumbnail(
        self,
        video: Union[str, Path, UploadedFile],
        output_path: Optional[Union[str, Path]] = None,
        time_position: float = 1.0
    ) -> str:
        """
        Generate thumbnail from video.
        
        Args:
            video: Video file
            output_path: Path to save thumbnail
            time_position: Time position in seconds to capture
        
        Returns:
            Path to saved thumbnail
        """
        try:
            # Handle uploaded file
            if isinstance(video, UploadedFile):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.tmp') as tmp:
                    for chunk in video.chunks():
                        tmp.write(chunk)
                    tmp_path = tmp.name
                video.seek(0)
                video_path = tmp_path
                cleanup = True
            else:
                video_path = str(video)
                cleanup = False
            
            # Open video
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise ValueError("Cannot open video file")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Calculate frame number
            frame_num = int(time_position * fps)
            frame_num = min(frame_num, total_frames - 1)
            
            # Seek to frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            cap.release()
            
            if not ret:
                raise ValueError("Cannot read frame from video")
            
            # Generate output path
            if output_path is None:
                output_dir = Path(settings.MEDIA_ROOT) / 'thumbnails'
                output_dir.mkdir(parents=True, exist_ok=True)
                output_path = output_dir / f"vthumb_{uuid.uuid4().hex}.jpg"
            
            # Resize and save
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pil_image.thumbnail(self.thumbnail_size, Image.Resampling.LANCZOS)
            pil_image.save(str(output_path), 'JPEG', quality=85)
            
            # Cleanup
            if cleanup:
                os.unlink(tmp_path)
            
            return str(output_path)
            
        except Exception as e:
            self.logger.error(f"Error generating video thumbnail: {e}")
            raise


# =============================================================================
# MAIN FILE HANDLER CLASS
# =============================================================================

class FileHandler:
    """
    Main file handler that combines validation and processing.
    
    Usage:
        handler = FileHandler()
        
        # Validate file
        is_valid, error = handler.validate_file(uploaded_file)
        
        # Process and save file
        file_info = handler.process_uploaded_file(uploaded_file)
    """
    
    def __init__(self):
        self.validator = FileValidator()
        self.image_handler = ImageHandler()
        self.video_handler = VideoHandler()
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def validate_file(
        self,
        file: Union[UploadedFile, str, Path],
        expected_type: str = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate a file.
        
        Args:
            file: File to validate
            expected_type: Expected file type
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        result = self.validator.validate(file, expected_type)
        return result.is_valid, result.error_message
    
    def process_uploaded_file(
        self,
        file: UploadedFile,
        save_directory: Optional[Path] = None,
        generate_thumbnail: bool = True
    ) -> FileInfo:
        """
        Process and save an uploaded file.
        
        Args:
            file: Uploaded file
            save_directory: Directory to save file (optional)
            generate_thumbnail: Whether to generate thumbnail
        
        Returns:
            FileInfo object with file details
        """
        # Validate file
        validation = self.validator.validate(file)
        if not validation.is_valid:
            raise ValueError(validation.error_message)
        
        # Generate unique filename
        original_filename = file.name
        ext = Path(original_filename).suffix.lower()
        unique_id = uuid.uuid4().hex
        date_path = datetime.now().strftime('%Y/%m/%d')
        saved_filename = f"{unique_id}{ext}"
        
        # Determine save directory
        if save_directory is None:
            save_directory = Path(settings.MEDIA_ROOT) / 'uploads' / date_path
        else:
            save_directory = Path(save_directory)
        
        save_directory.mkdir(parents=True, exist_ok=True)
        
        # Save file
        file_path = save_directory / saved_filename
        
        with open(file_path, 'wb') as dest:
            for chunk in file.chunks():
                dest.write(chunk)
        
        file.seek(0)
        
        # Calculate hash
        file_hash = self._calculate_file_hash(file)
        file.seek(0)
        
        # Get metadata based on file type
        if validation.file_type == 'image':
            metadata = self.image_handler.get_image_metadata(file_path)
            width = metadata['width']
            height = metadata['height']
            duration = None
            fps = None
            frame_count = None
        else:
            metadata = self.video_handler.get_video_metadata(file_path)
            width = metadata['width']
            height = metadata['height']
            duration = metadata['duration']
            fps = metadata['fps']
            frame_count = metadata['frame_count']
        
        # Generate thumbnail
        thumbnail_path = None
        if generate_thumbnail:
            try:
                if validation.file_type == 'image':
                    thumbnail_path = self.image_handler.generate_thumbnail(file_path)
                else:
                    thumbnail_path = self.video_handler.generate_thumbnail(file_path)
            except Exception as e:
                self.logger.warning(f"Failed to generate thumbnail: {e}")
        
        # Create FileInfo
        file_info = FileInfo(
            original_filename=original_filename,
            saved_filename=saved_filename,
            file_path=str(file_path),
            file_type=validation.file_type,
            mime_type=validation.mime_type,
            file_size=validation.file_size,
            file_hash=file_hash,
            width=width,
            height=height,
            duration=duration,
            fps=fps,
            frame_count=frame_count,
            thumbnail_path=thumbnail_path,
            metadata=metadata,
        )
        
        return file_info
    
    def _calculate_file_hash(self, file: BinaryIO, algorithm: str = 'sha256') -> str:
        """Calculate file hash"""
        hasher = hashlib.new(algorithm)
        
        if hasattr(file, 'seek'):
            file.seek(0)
        
        for chunk in iter(lambda: file.read(65536), b''):
            hasher.update(chunk)
        
        return hasher.hexdigest()


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def validate_file(
    file: Union[UploadedFile, str, Path],
    expected_type: str = None
) -> Tuple[bool, Optional[str]]:
    """Convenience function to validate a file"""
    handler = FileHandler()
    return handler.validate_file(file, expected_type)


def validate_image(file: Union[UploadedFile, str, Path]) -> Tuple[bool, Optional[str]]:
    """Convenience function to validate an image"""
    return validate_file(file, 'image')


def validate_video(file: Union[UploadedFile, str, Path]) -> Tuple[bool, Optional[str]]:
    """Convenience function to validate a video"""
    return validate_file(file, 'video')


def generate_thumbnail(
    file: Union[str, Path, np.ndarray],
    output_path: Optional[str] = None
) -> str:
    """Convenience function to generate thumbnail"""
    handler = ImageHandler()
    return handler.generate_thumbnail(file, output_path)


def get_image_metadata(image: Union[str, Path]) -> Dict[str, Any]:
    """Convenience function to get image metadata"""
    handler = ImageHandler()
    return handler.get_image_metadata(image)


def get_video_metadata(video: Union[str, Path]) -> Dict[str, Any]:
    """Convenience function to get video metadata"""
    handler = VideoHandler()
    return handler.get_video_metadata(video)


def save_uploaded_file(
    file: UploadedFile,
    generate_thumb: bool = True
) -> FileInfo:
    """Convenience function to save uploaded file"""
    handler = FileHandler()
    return handler.process_uploaded_file(file, generate_thumbnail=generate_thumb)


def cleanup_temp_files(max_age_hours: int = 24):
    """
    Clean up temporary files older than specified age.
    
    Args:
        max_age_hours: Maximum age in hours
    """
    temp_dir = Path(settings.MEDIA_ROOT) / 'temp'
    
    if not temp_dir.exists():
        return
    
    from datetime import timedelta
    cutoff = datetime.now() - timedelta(hours=max_age_hours)
    
    count = 0
    for file_path in temp_dir.glob('*'):
        if file_path.is_file():
            mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
            if mtime < cutoff:
                try:
                    file_path.unlink()
                    count += 1
                except Exception as e:
                    logger.warning(f"Failed to delete temp file: {e}")
    
    logger.info(f"Cleaned up {count} temp files")