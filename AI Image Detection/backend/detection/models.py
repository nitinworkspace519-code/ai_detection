import os
import uuid
from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone


def upload_to_path(instance, filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    date_path = timezone.now().strftime("%Y/%m/%d")
    return f"uploads/{date_path}/{uuid.uuid4().hex}{ext}"


def thumbnail_to_path(instance, filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower() or ".jpg"
    date_path = timezone.now().strftime("%Y/%m/%d")
    return f"thumbnails/{date_path}/thumb_{uuid.uuid4().hex}{ext}"


class MediaFile(models.Model):
    """
    Stores the uploaded media and basic metadata.

    Security model:
    - If user is logged in => link to user
    - If anonymous => link to session_key
    Access to results/history is restricted by (user OR session_key).
    """

    FILE_TYPE_CHOICES = (
        ("image", "Image"),
        ("video", "Video"),
    )

    STATUS_CHOICES = (
        ("pending", "Pending"),
        ("processing", "Processing"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)

    user = models.ForeignKey(User, null=True, blank=True, on_delete=models.SET_NULL, related_name="media_files")
    session_key = models.CharField(max_length=64, blank=True, db_index=True)

    file_type = models.CharField(max_length=10, choices=FILE_TYPE_CHOICES)
    original_file = models.FileField(upload_to=upload_to_path)
    thumbnail = models.ImageField(upload_to=thumbnail_to_path, null=True, blank=True)

    original_filename = models.CharField(max_length=255)
    file_size = models.BigIntegerField(default=0)
    mime_type = models.CharField(max_length=120, blank=True)

    width = models.IntegerField(null=True, blank=True)
    height = models.IntegerField(null=True, blank=True)

    # video fields
    duration = models.FloatField(null=True, blank=True)   # seconds
    fps = models.FloatField(null=True, blank=True)
    frame_count = models.IntegerField(null=True, blank=True)

    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    error_message = models.TextField(blank=True)

    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return f"{self.file_type} - {self.original_filename}"

    def get_file_extension(self) -> str:
        return os.path.splitext(self.original_filename)[1].lower()

    def get_file_size_display(self) -> str:
        size = float(self.file_size or 0)
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} PB"

    def delete(self, using=None, keep_parents=False):
        # Delete files from disk
        if self.original_file and hasattr(self.original_file, "path") and os.path.exists(self.original_file.path):
            try:
                os.remove(self.original_file.path)
            except OSError:
                pass

        if self.thumbnail and hasattr(self.thumbnail, "path") and os.path.exists(self.thumbnail.path):
            try:
                os.remove(self.thumbnail.path)
            except OSError:
                pass

        return super().delete(using=using, keep_parents=keep_parents)


class DetectionResult(models.Model):
    """
    Stores final analysis results.

    Scores are stored as percentage (0..100):
    - confidence_score (final probability/score shown to user)
    - deep_learning_score, forensic_score, frequency_score, noise_score, metadata_score
    """

    VERDICT_CHOICES = (
        ("ai_generated", "AI Generated"),
        ("human_created", "Human Created"),
        ("uncertain", "Uncertain"),
    )

    CONFIDENCE_LEVEL_CHOICES = (
        ("very_low", "Very Low (0-20%)"),
        ("low", "Low (20-40%)"),
        ("medium", "Medium (40-60%)"),
        ("high", "High (60-80%)"),
        ("very_high", "Very High (80-100%)"),
    )

    media_file = models.OneToOneField(MediaFile, on_delete=models.CASCADE, related_name="detection_result")

    is_ai_generated = models.BooleanField(default=False)
    verdict = models.CharField(max_length=20, choices=VERDICT_CHOICES, default="uncertain")

    confidence_score = models.FloatField(default=0.0)  # 0..100
    confidence_level = models.CharField(max_length=20, choices=CONFIDENCE_LEVEL_CHOICES, default="medium")

    deep_learning_score = models.FloatField(default=0.0)  # 0..100 (optional if you add DL)
    forensic_score = models.FloatField(default=0.0)       # 0..100
    frequency_score = models.FloatField(default=0.0)      # 0..100
    noise_score = models.FloatField(default=0.0)          # 0..100
    metadata_score = models.FloatField(default=0.0)       # 0..100

    deep_learning_analysis = models.JSONField(default=dict, blank=True)
    forensic_analysis = models.JSONField(default=dict, blank=True)
    frequency_analysis = models.JSONField(default=dict, blank=True)
    noise_analysis = models.JSONField(default=dict, blank=True)
    metadata_analysis = models.JSONField(default=dict, blank=True)

    # video-only extras (optional)
    temporal_analysis = models.JSONField(default=dict, blank=True)
    motion_analysis = models.JSONField(default=dict, blank=True)
    audio_analysis = models.JSONField(default=dict, blank=True)

    processing_time = models.FloatField(default=0.0)  # seconds
    model_version = models.CharField(max_length=50, default="forensic-v1")

    analyzed_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-analyzed_at"]

    def __str__(self):
        return f"{self.media_file.original_filename} => {self.verdict} ({self.confidence_score:.1f}%)"

    @property
    def verdict_class(self) -> str:
        """
        Used by results.html to color verdict card.
        """
        if self.verdict == "ai_generated":
            return "ai-generated"
        if self.verdict == "human_created":
            return "human-created"
        return "uncertain"

    def save(self, *args, **kwargs):
        # Keep fields consistent
        score = float(self.confidence_score or 0.0)
        score = max(0.0, min(100.0, score))
        self.confidence_score = score

        # Determine confidence level
        if score <= 20:
            self.confidence_level = "very_low"
        elif score <= 40:
            self.confidence_level = "low"
        elif score <= 60:
            self.confidence_level = "medium"
        elif score <= 80:
            self.confidence_level = "high"
        else:
            self.confidence_level = "very_high"

        # Verdict logic: if score near 50 => uncertain
        # Here score represents "AI probability" in percent
        if 45 <= score <= 55:
            self.verdict = "uncertain"
            self.is_ai_generated = False
        else:
            self.is_ai_generated = score > 50
            self.verdict = "ai_generated" if self.is_ai_generated else "human_created"

        super().save(*args, **kwargs)