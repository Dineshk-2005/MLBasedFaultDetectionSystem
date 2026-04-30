import os
import yaml
import tensorflow as tf
from object_detection.utils import dataset_util

# 1. Folder paths
YOLO_DIR = os.path.join(os.getcwd(), "yolo_dataset")  # 👈 Your dataset folder
ANNOTATIONS_DIR = os.path.join(YOLO_DIR, "labels")
IMAGES_DIR = os.path.join(YOLO_DIR, "images")

# 2. Load class map from data.yaml
def load_class_map():
    with open(os.path.join(YOLO_DIR, "data.yaml"), 'r') as f:
        data = yaml.safe_load(f)
    return {i: name for i, name in enumerate(data['names'])}

# 3. Create TFExample from 1 image + 1 label
def create_tf_example(image_path, label_path, class_map):
    img_name = os.path.basename(image_path)

    with tf.io.gfile.GFile(image_path, 'rb') as fid:
        encoded_image_data = fid.read()

    image_format = b'jpg' if image_path.endswith('.jpg') else b'png'

    img = tf.io.decode_image(encoded_image_data)
    height, width = img.shape[:2]

    xmins, xmaxs, ymins, ymaxs, classes_text, classes = [], [], [], [], [], []

    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                class_id = int(parts[0])
                x_center, y_center, w, h = map(float, parts[1:])

                # YOLO format to TensorFlow format
                xmin = (x_center - w / 2)
                xmax = (x_center + w / 2)
                ymin = (y_center - h / 2)
                ymax = (y_center + h / 2)

                xmins.append(xmin)
                xmaxs.append(xmax)
                ymins.append(ymin)
                ymaxs.append(ymax)
                classes_text.append(class_map[class_id].encode('utf8'))
                classes.append(class_id + 1)  # TensorFlow labels start from 1

    tf_example = tf.train.Example(features=tf.train.Features(feature={
        'image/height': dataset_util.int64_feature(height),
        'image/width': dataset_util.int64_feature(width),
        'image/filename': dataset_util.bytes_feature(img_name.encode('utf8')),
        'image/source_id': dataset_util.bytes_feature(img_name.encode('utf8')),
        'image/encoded': dataset_util.bytes_feature(encoded_image_data),
        'image/format': dataset_util.bytes_feature(image_format),
        'image/object/bbox/xmin': dataset_util.float_list_feature(xmins),
        'image/object/bbox/xmax': dataset_util.float_list_feature(xmaxs),
        'image/object/bbox/ymin': dataset_util.float_list_feature(ymins),
        'image/object/bbox/ymax': dataset_util.float_list_feature(ymaxs),
        'image/object/class/text': dataset_util.bytes_list_feature(classes_text),
        'image/object/class/label': dataset_util.int64_list_feature(classes),
    }))
    return tf_example

# 4. Write TFRecord
def generate(record_type):
    class_map = load_class_map()
    output_path = os.path.join(YOLO_DIR, f"{record_type}.record")
    writer = tf.io.TFRecordWriter(output_path)

    images_path = os.path.join(IMAGES_DIR, record_type)
    labels_path = os.path.join(ANNOTATIONS_DIR, record_type)

    for filename in os.listdir(images_path):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(images_path, filename)
            label_path = os.path.join(labels_path, filename.replace('.jpg', '.txt').replace('.png', '.txt'))
            tf_example = create_tf_example(image_path, label_path, class_map)
            writer.write(tf_example.SerializeToString())

    writer.close()
    print(f"✅ Successfully created {record_type}.record at {output_path}")

# 5. Run for train and valid
if __name__ == '__main__':
    generate("train")
    generate("valid")
