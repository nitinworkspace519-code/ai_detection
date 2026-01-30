# AI Image/Video Detection (Django) — Offline (No External APIs)

This project is a Django-based web application that analyzes **images and videos** to estimate whether the content is **AI-generated** or **human-created**. It runs **fully offline** (no external detection APIs). The detection quality comes from a **forensic + statistical analysis pipeline**, and the code is structured so you can later plug in your own trained deep-learning models.

---

## Features

### Upload & UI
- Upload **images** or **videos**
- Drag-and-drop UI + upload progress
- Results page with:
  - verdict (AI / human / uncertain)
  - confidence score
  - breakdown of forensic sub-scores
- History page:
  - shows previous analyses
  - search + filters
  - delete items safely

### Offline Detection (No API Calls)
- Image forensic analysis includes:
  - ELA (Error Level Analysis)
  - noise patterns (wavelet noise)
  - frequency domain analysis (FFT / DCT)
  - texture (LBP / GLCM)
  - edge statistics
  - metadata/EXIF clues
- Video detection includes:
  - frame sampling
  - per-frame forensic scoring
  - aggregation into final decision
  - variance-based confidence scoring

---

## Folder Structure (Important)

### `media/`
- `media/uploads/`  
  Stores **original uploaded files** (images/videos).
- `media/results/`  
  Intended to store **generated analysis outputs** (ELA images, noise maps, charts, PDFs).  
  *(May be empty unless you enable saving visualizations.)*

### `static/`
- `static/css/` — site stylesheets  
- `static/js/` — frontend scripts (upload logic, filtering, etc.)  
- `static/images/` — UI assets (logo, favicon, illustrations)

### `detection/`
Django app containing:
- models for uploaded files + detection results
- views and API endpoints
- forensic analyzer + feature extractors + visualization utilities

---

## Requirements

- Python 3.10+ recommended
- pip / virtualenv
- (Optional but recommended) FFmpeg for better video handling (moviepy uses it)

---

## Installation & Setup

### 1) Clone / open project folder
```bash
cd your_project_folder