# MLBased Fault Detection System

A real-time industrial fault detection system built on edge hardware, combining computer vision and machine learning to identify equipment faults without cloud dependency.

## What It Does

Continuously monitors industrial equipment using a camera feed. Detects faults in real time using an SSD MobileNet V2 FPN model trained on 9 fault classes — achieving 93–95% detection confidence on test images.

## Tech Stack

| Layer | Technology |
|---|---|
| Model Architecture | SSD MobileNet V2 FPN |
| Input Size | 320x320 |
| Training Framework | TensorFlow Object Detection API |
| Data Annotation | Roboflow |
| Language | Python |

## Detection Results

The model successfully detects bearing faults with high confidence:
- bearing present: 93% confidence
- no bearing: 95% confidence

## Scripts

| File | Purpose |
|---|---|
| csv_to_tfrecord.py | Convert CSV annotations to TFRecord format |
| generate_tfrecord.py | Generate TFRecord from YOLO dataset |
| dataset_util.py | Utility functions for dataset handling |
| detect_test_images.py | Run detection on a single image |
| detect_test_images_all.py | Batch detection on test folder |
| detect_uploaded_images.py | Detection on custom uploaded images |
| exporter_main_v2.py | Export trained model to SavedModel format |
| pipeline.config | SSD MobileNet V2 FPN training configuration |

## How to Run

### Install dependencies
pip install tensorflow opencv-python pandas

### Run detection on an image
python detect_test_images.py

### Run batch detection
python detect_test_images_all.py

## Author

P. S. Dinesh Kumar
LinkedIn: https://linkedin.com/in/dinesh-kumar-p-s-2249a6355
Email: dineshkumar.p.s.2005@gmail.com
