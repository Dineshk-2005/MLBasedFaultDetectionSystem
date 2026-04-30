import tensorflow as tf
import numpy as np
import cv2
import os
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as viz_utils

# Paths
PATH_TO_SAVED_MODEL = r"C:\tf_project\exported_model\saved_model"
PATH_TO_LABELS = r"C:\tf_project\NEW_ONE.v1i.tensorflow\label_map.pbtxt"
TEST_IMAGES_DIR = r"C:\tf_project\NEW_ONE.v1i.tensorflow\test"
OUTPUT_DIR = r"C:\tf_project\detections"

# Load model
print("Loading model...")
detect_fn = tf.saved_model.load(PATH_TO_SAVED_MODEL)
print("Model loaded successfully!")

# Load label map
category_index = label_map_util.create_category_index_from_labelmap(PATH_TO_LABELS, use_display_name=True)

# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

# List all images
image_extensions = ['jpg', 'jpeg', 'png']
test_images = [f for f in os.listdir(TEST_IMAGES_DIR) if f.split('.')[-1].lower() in image_extensions]

# Detection counters
correct_detections = 0

for image_name in test_images:
    image_path = os.path.join(TEST_IMAGES_DIR, image_name)
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor(image_rgb)
    input_tensor = input_tensor[tf.newaxis, ...]

    detections = detect_fn(input_tensor)

    num_detections = int(detections.pop('num_detections'))
    detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
    boxes = detections['detection_boxes']
    classes = detections['detection_classes'].astype(np.int32)
    scores = detections['detection_scores']

    # Check detection above 50% confidence
    if np.any(scores > 0.5):
        correct_detections += 1

    # Draw detections
    viz_utils.visualize_boxes_and_labels_on_image_array(
        image,
        boxes,
        classes,
        scores,
        category_index,
        use_normalized_coordinates=True,
        max_boxes_to_draw=20,
        min_score_thresh=0.5,
        agnostic_mode=False
    )

    # Save detected image
    save_path = os.path.join(OUTPUT_DIR, image_name)
    cv2.imwrite(save_path, image)

# Accuracy
accuracy = (correct_detections / len(test_images)) * 100
print(f"\n✅ Detection Accuracy: {accuracy:.2f}%")
print(f"✅ All detection images saved in: {OUTPUT_DIR}")
