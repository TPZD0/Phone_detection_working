diff --git a/c:\Users\ASUS\OneDrive\Desktop\for_projects\Phone_detection_working\README.md b/c:\Users\ASUS\OneDrive\Desktop\for_projects\Phone_detection_working\README.md
new file mode 100644
--- /dev/null
+++ b/c:\Users\ASUS\OneDrive\Desktop\for_projects\Phone_detection_working\README.md
@@ -0,0 +1,216 @@
+# Phone_detection_working
+
+A real-time phone usage detection project built with YOLO, OpenCV, and webcam inference.
+
+This project detects `person` and `cell-phone` objects from a live camera feed, checks whether a detected phone is close to a detected person, tracks how long that proximity lasts, and can send an alert through LINE with an uploaded snapshot when the threshold is exceeded.
+
+## What this project does
+
+- Opens a live webcam feed
+- Loads a trained YOLO model from `Real.pt`
+- Detects two classes:
+  - `cell-phone`
+  - `person`
+- Filters detections by confidence
+- Checks whether a person and phone are close using bounding box IoU
+- Tracks how long the person remains near the phone
+- Applies a short grace period to avoid resetting immediately
+- Captures a frame when the alert threshold is reached
+- Uploads the capture to Cloudinary
+- Sends a LINE broadcast message with or without the image
+- Displays live detection boxes and status text on screen
+
+## Tech stack
+
+- Python
+- Ultralytics YOLO
+- OpenCV
+- NumPy
+- Requests
+- Cloudinary
+- LINE Messaging API
+
+## Project structure
+
+```text
+Phone_detection_working/
+|-- combine.py
+|-- Real.pt
+|-- requirements.txt
+|-- environment.yml
+|-- README.md
+|-- Model_train/
+|   |-- README.txt
+|   |-- perfomace log.txt
+|   |-- matrix1.png
+|   `-- matrix-normalize.png
+`-- ultralytics-main/
+```
+
+## Files overview
+
+- `combine.py`: Main live inference and alert script
+- `Real.pt`: Trained YOLO weights used for detection
+- `requirements.txt`: Python dependencies
+- `environment.yml`: Conda environment definition
+- `Model_train/README.txt`: Short training summary
+- `Model_train/perfomace log.txt`: Validation metrics and speed log
+- `ultralytics-main/`: Local copy of the Ultralytics source tree
+
+## How it works
+
+1. The script loads the trained YOLO model from `Real.pt`.
+2. The webcam feed is read frame by frame.
+3. YOLO detects `person` and `cell-phone` objects in each frame.
+4. Detections below the confidence threshold are ignored.
+5. The script compares phone and person boxes using IoU.
+6. If the boxes are close enough, the system marks the person as near the phone.
+7. The duration is tracked in real time.
+8. If the person stays near the phone long enough, a frame is saved.
+9. The saved image is uploaded to Cloudinary.
+10. A LINE broadcast alert is sent with the uploaded image URL if available.
+
+## Default settings in `combine.py`
+
+- `MODEL_PATH = "Real.pt"`
+- `PERSON_CLASS = 1`
+- `PHONE_CLASS = 0`
+- `CONFIDENCE_THRESHOLD = 0.3`
+- `GRACE_PERIOD = 2.0`
+- `NOTIFICATION_PERIOD = 10.0`
+- `CAPTURE_DIR = "captures"`
+
+The current proximity check uses IoU with a small threshold:
+
+- `iou_threshold = 0.05`
+
+## Requirements
+
+- Python 3.10 recommended
+- A webcam
+- Internet access for Cloudinary upload and LINE broadcast alerts
+- Required libraries:
+  - `ultralytics`
+  - `opencv-python`
+  - `numpy`
+  - `requests`
+  - `cloudinary`
+
+## Installation
+
+Install with `pip`:
+
+```bash
+pip install -r requirements.txt
+```
+
+Or create the Conda environment:
+
+```bash
+conda env create -f environment.yml
+conda activate yolo-env
+pip install requests
+```
+
+## Setup
+
+Before running alerts, configure:
+
+1. Your LINE channel access token in `combine.py`
+2. These environment variables for Cloudinary:
+
+```bash
+CLOUDINARY_CLOUD_NAME=your_cloud_name
+CLOUDINARY_API_KEY=your_api_key
+CLOUDINARY_API_SECRET=your_api_secret
+```
+
+In the current code, the token is stored here:
+
+```python
+CHANNEL_ACCESS_TOKEN = ""
+```
+
+If you leave the token or Cloudinary credentials empty, the alert flow will not work correctly.
+
+## How to run
+
+From the project folder:
+
+```bash
+python combine.py
+```
+
+Press `q` to close the live detection window.
+
+## On-screen output
+
+The app displays:
+
+- person bounding boxes
+- phone bounding boxes
+- `Near phone` status
+- total proximity time in seconds
+
+Window title:
+
+```text
+YOLO Proximity Tracker
+```
+
+## Training notes
+
+Included training notes say the model is:
+
+- `YOLOv8s` fine-tuned
+- trained for two classes:
+  - `cell-phone`
+  - `person`
+
+Recommended inference settings from `Model_train/README.txt`:
+
+- `conf = 0.2`
+- `imgsz = 960`
+
+## Validation metrics
+
+From `Model_train/perfomace log.txt`:
+
+- Precision: `0.9751`
+- Recall: `0.9792`
+- mAP50: `0.9848`
+- mAP50-95: `0.8680`
+- Cell-phone AP: `0.8384`
+- Person AP: `0.8977`
+- Inference speed: about `24.4 ms` per image
+
+## Notes
+
+- The code uses IoU overlap as a simple proximity rule.
+- Proximity is not based on physical distance estimation.
+- A grace period helps prevent quick flickers from resetting the timer.
+- Alerts are sent only once per near-phone session after the threshold is reached.
+- Captured alert images are saved locally in the `captures` folder.
+
+## Limitations
+
+- IoU is only an approximate proximity signal and may not represent real-world distance accurately.
+- The script assumes class `0` is `cell-phone` and class `1` is `person`.
+- The webcam is hardcoded to device index `0`.
+- The LINE token is currently hardcoded in the script instead of being loaded from environment variables.
+- Alert delivery depends on external network services.
+- Lighting, occlusion, and camera angle can affect detection quality.
+
+## Future improvements
+
+- Move secrets fully into environment variables
+- Add configurable camera index and thresholds
+- Save structured alert logs to CSV or JSON
+- Support video file input in addition to webcam input
+- Use distance-based logic instead of only box IoU
+- Add a cooldown between repeated alerts
+- Build a small dashboard for alert history
+
+## Author
+
+Built as a YOLO-based phone proximity detection and alert system using live webcam inference.
