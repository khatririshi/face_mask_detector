# download_models.py - Downloads face detection models

import urllib.request
import os
import ssl

# Fix for SSL certificate issues
ssl._create_default_https_context = ssl._create_unverified_context

print("=" * 50)
print("DOWNLOADING FACE DETECTION MODELS")
print("=" * 50)

# Create models folder if it doesn't exist
if not os.path.exists("models"):
    os.makedirs("models")
    print("✓ Created models folder")

# Download face detection config file
print("\n📥 Downloading model configuration file...")
url1 = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
try:
    urllib.request.urlretrieve(url1, "models/deploy.prototxt")
    print("✓ Saved as: models/deploy.prototxt")
except Exception as e:
    print(f"❌ Error downloading: {e}")

# Download face detection model file
print("\n📥 Downloading face detection model (this may take a few minutes)...")
url2 = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
try:
    urllib.request.urlretrieve(url2, "models/res10_300x300_ssd_iter_140000.caffemodel")
    print("✓ Saved as: models/res10_300x300_ssd_iter_140000.caffemodel")
except Exception as e:
    print(f"❌ Error downloading: {e}")

print("\n" + "=" * 50)
print("✅ DOWNLOAD COMPLETE!")
print("=" * 50)
print("\nFiles in your models folder:")
if os.path.exists("models"):
    for file in os.listdir("models"):
        print(f"   - {file}")