from django.contrib import admin
from .models import MediaFile, DetectionResult


@admin.register(MediaFile)
class MediaFileAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "file_type",
        "original_filename",
        "status",
        "file_size",
        "uploaded_at",
        "processed_at",
        "user",
    )
    list_filter = ("file_type", "status", "uploaded_at")
    search_fields = ("original_filename", "mime_type", "session_key", "user__username")
    readonly_fields = ("uploaded_at", "processed_at")
    ordering = ("-uploaded_at",)

    fieldsets = (
        ("Ownership", {"fields": ("user", "session_key")}),
        ("File", {"fields": ("file_type", "original_filename", "original_file", "thumbnail")}),
        ("Metadata", {"fields": ("mime_type", "file_size", "width", "height", "duration", "fps", "frame_count")}),
        ("Status", {"fields": ("status", "error_message", "uploaded_at", "processed_at")}),
    )


@admin.register(DetectionResult)
class DetectionResultAdmin(admin.ModelAdmin):
    list_display = (
        "media_file",
        "verdict",
        "confidence_score",
        "confidence_level",
        "processing_time",
        "model_version",
        "analyzed_at",
    )
    list_filter = ("verdict", "confidence_level", "analyzed_at")
    search_fields = ("media_file__original_filename", "model_version")
    readonly_fields = ("analyzed_at",)

    fieldsets = (
        ("Main Result", {"fields": ("media_file", "verdict", "is_ai_generated", "confidence_score", "confidence_level")}),
        ("Scores", {"fields": ("deep_learning_score", "forensic_score", "frequency_score", "noise_score", "metadata_score")}),
        ("Analyses (JSON)", {"fields": ("deep_learning_analysis", "forensic_analysis", "frequency_analysis", "noise_analysis", "metadata_analysis")}),
        ("Video Analyses (JSON)", {"fields": ("temporal_analysis", "motion_analysis", "audio_analysis")}),
        ("Processing", {"fields": ("processing_time", "model_version", "analyzed_at")}),
    )