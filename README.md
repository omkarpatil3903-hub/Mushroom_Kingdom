# Mushroom Kingdom - Mushroom Classification

Flask app + TensorFlow model for classifying mushroom images into:
- Boletus
- Lactarius
- Russula

## Project Structure
- `Dataset/` - training and test images
- `Flask/` - inference web app (`app.py`, `templates/`, `uploads/`, `mushroom.h5`)
- `IBM/` - training notebook (`Mushroom_Classification.ipynb`)

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run the Flask app:
   - `cd Flask`
   - `python app.py`
4. Open `http://127.0.0.1:5000`

## Environment Variables
- `FLASK_DEBUG` - set to `1` for debug mode, `0` for production-safe default.
- `PORT` - optional custom server port (default `5000`).

## Training Notes
- Notebook now uses local dataset paths (`../Dataset/train`, `../Dataset/test`).
- Export trained model directly to `../Flask/mushroom.h5`.
- Keep training/inference preprocessing consistent (`x / 255.0`).

## Security Notes
- App accepts only image uploads (`jpg`, `jpeg`, `png`, `webp`).
- Upload size is limited to 5 MB.
- Uploaded files are deleted after prediction.
