import tensorflow as tf
import numpy as np
import cv2
import os

# Path to exported model and label map
PATH_TO_SAVED_MODEL = r"C:\tf_project\exported_model\saved_model"
PATH_TO_LABELS = r"C:\tf_project\NEW_ONE.v1i.tensorflow\label_map.pbtxt"  # Update this if needed
PATH_TO_IMAGE = r"C:\tf_project\IMG_20250225_180843194.jpg"  # Change to your test image

# Load the saved model
print("Loading model...")
detect_fn = tf.saved_model.load(PATH_TO_SAVED_MODEL)
print("Model loaded successfully!")

# Load label map
from object_detection.utils import label_map_util

category_index = label_map_util.create_category_index_from_labelmap(PATH_TO_LABELS, use_display_name=True)

# Load image
image = cv2.imread(PATH_TO_IMAGE)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
input_tensor = tf.convert_to_tensor(image_rgb)
input_tensor = input_tensor[tf.newaxis, ...]

# Perform detection
detections = detect_fn(input_tensor)

# Process the outputs
num_detections = int(detections.pop('num_detections'))
detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
boxes = detections['detection_boxes']
classes = detections['detection_classes'].astype(np.int32)
scores = detections['detection_scores']

# Draw results on image
from object_detection.utils import visualization_utils as viz_utils

viz_utils.visualize_boxes_and_labels_on_image_array(
    image,
    boxes,
    classes,
    scores,
    category_index,
    use_normalized_coordinates=True,
    max_boxes_to_draw=20,
    min_score_thresh=0.5,
    agnostic_mode=False)

# Save the detection image
output_path = r"C:\tf_project\detected_image.jpg"  # Save path
cv2.imwrite(output_path, image)
print(f"Detection result saved at {output_path}")

# Show image
resized_image = cv2.resize(image, (1280, 720))  # Resize to 1280x720
cv2.imshow('Detection', resized_image)
cv2.imshow('Detection', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
