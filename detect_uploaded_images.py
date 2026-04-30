import tensorflow as tf
import numpy as np
import cv2
import os
from object_detection.utils import label_map_util, visualization_utils as viz_utils

# Paths
PATH_TO_SAVED_MODEL = r"C:\tf_project\exported_model\saved_model"
PATH_TO_LABELS = r"C:\tf_project\NEW_ONE.v1i.tensorflow\label_map.pbtxt"

# List of uploaded images
IMAGE_PATHS = [
    r"C:\tf_project\IMG_20250225_180609984.jpg",
    r"C:\tf_project\IMG_20250225_180837417.jpg",`
]

OUTPUT_DIR = r"C:\tf_project\detections"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model
print("Loading model...")
detect_fn = tf.saved_model.load(PATH_TO_SAVED_MODEL)
print("Model loaded successfully!")

# Load label map
category_index = label_map_util.create_category_index_from_labelmap(PATH_TO_LABELS, use_display_name=True)

correct_predictions = 0
total_images = len(IMAGE_PATHS)

for image_path in IMAGE_PATHS:
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error reading {image_path}. Skipping...")
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor(image_rgb)[tf.newaxis, ...]

    detections = detect_fn(input_tensor)

    # Process detections
    num_detections = int(detections.pop('num_detections'))
    detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
    boxes = detections['detection_boxes']
    classes = detections['detection_classes'].astype(np.int32)
    scores = detections['detection_scores']

    # Filtering: Only keep detections above 0.6 threshold
    min_score_thresh = 0.6
    valid_detections = [i for i in range(num_detections) if scores[i] >= min_score_thresh]

    if valid_detections:
        correct_predictions += 1

    # Draw boxes
    viz_utils.visualize_boxes_and_labels_on_image_array(
        image,
        boxes,
        classes,
        scores,
        category_index,
        use_normalized_coordinates=True,
        max_boxes_to_draw=20,
        min_score_thresh=min_score_thresh,
        agnostic_mode=False)

    # Save result
    filename = os.path.basename(image_path)
    save_path = os.path.join(OUTPUT_DIR, f"detection_{filename}")
    cv2.imwrite(save_path, image)

accuracy = (correct_predictions / total_images) * 100.0
print(f"\n✅ Detection Accuracy: {accuracy:.2f}%")
print(f"✅ Detection images saved at: {OUTPUT_DIR}")
import glob

# Automatically open saved detection images
saved_images = glob.glob(os.path.join(OUTPUT_DIR, "*.jpg"))
for img_path in saved_images:
    img = cv2.imread(img_path)
    if img is not None:
        cv2.imshow(f"Detection - {os.path.basename(img_path)}", img)
        cv2.waitKey(500)
        cv2.destroyAllWindows()
