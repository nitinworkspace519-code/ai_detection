# ai_detector/wsgi.py
"""
WSGI config for ai_detector project.

It exposes the WSGI callable as a module-level variable named ``application``.
"""

import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'ai_detector.settings')

application = get_wsgi_application() 