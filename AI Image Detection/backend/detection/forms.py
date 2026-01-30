from django import forms
from django.conf import settings
from pathlib import Path

from .models import MediaFile


class UploadForm(forms.Form):
    """
    Simple upload form used by UploadView if needed.
    Your upload.html posts via AJAX to api_upload, but this form is still useful
    for server-side validation and reusability.
    """

    MEDIA_TYPE_CHOICES = (
        ("image", "Image"),
        ("video", "Video"),
    )

    mediaType = forms.ChoiceField(choices=MEDIA_TYPE_CHOICES, required=False)
    file = forms.FileField(required=True)

    def clean_file(self):
        f = self.cleaned_data["file"]
        max_size = getattr(settings, "DATA_UPLOAD_MAX_MEMORY_SIZE", 500 * 1024 * 1024)

        if f.size <= 0:
            raise forms.ValidationError("File is empty.")
        if f.size > max_size:
            raise forms.ValidationError("File is too large.")

        ext = Path(f.name).suffix.lower()
        allowed_images = getattr(settings, "ALLOWED_IMAGE_EXTENSIONS", [])
        allowed_videos = getattr(settings, "ALLOWED_VIDEO_EXTENSIONS", [])

        if ext not in allowed_images + allowed_videos:
            raise forms.ValidationError(f"Unsupported file extension: {ext}")

        return f

    def clean(self):
        cleaned = super().clean()
        f = cleaned.get("file")
        media_type = cleaned.get("mediaType")

        if not f:
            return cleaned

        ext = Path(f.name).suffix.lower()
        allowed_images = getattr(settings, "ALLOWED_IMAGE_EXTENSIONS", [])
        allowed_videos = getattr(settings, "ALLOWED_VIDEO_EXTENSIONS", [])

        detected = "image" if ext in allowed_images else ("video" if ext in allowed_videos else None)

        # If user explicitly selected a type, enforce it
        if media_type and detected and media_type != detected:
            raise forms.ValidationError(f"Selected type is {media_type} but uploaded file looks like {detected}.")

        cleaned["detected_type"] = detected
        return cleaned