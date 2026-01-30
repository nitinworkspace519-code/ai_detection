from django.apps import AppConfig


class DetectionConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "detection"
    verbose_name = "AI Detection"

    def ready(self):
        # If you later add signals, import them here.
        # Example:
        # import detection.signals  # noqa
        pass