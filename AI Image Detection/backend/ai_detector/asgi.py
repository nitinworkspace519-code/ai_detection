# ai_detector/asgi.py
"""
ASGI config for ai_detector project.

It exposes the ASGI callable as a module-level variable named ``application``.
"""

import os
from django.core.asgi import get_asgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'ai_detector.settings')

application = get_asgi_application()