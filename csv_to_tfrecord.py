import os
import pandas as pd
import tensorflow as tf
from object_detection.utils import dataset_util

# Set paths
BASE_DIR = r"C:\m1\NEW ONE.v1i.tensorflow"
LABEL_MAP_PATH = os.path.join(BASE_DIR, "label_map.pbtxt")

# Create a dictionary from label_map
def load_label_map(label_map_path):
    label_map = {}
    with open(label_map_path, "r") as f:
        for line in f:
            if "id:" in line:
                id = int(line.strip().split(":")[1])
            if "name:" in line:
                name = line.strip().split(":")[1].strip().replace("'", "")
                label_map[name] = id
    return label_map

# Create TFRecord for a given folder
def create_tf_record(folder_name, label_map_dict):
    folder_path = os.path.join(BASE_DIR, folder_name)
    csv_path = os.path.join(folder_path, "_annotations.csv")
    images_dir = folder_path

    writer = tf.io.TFRecordWriter(os.path.join(BASE_DIR, f"{folder_name}.record"))
    df = pd.read_csv(csv_path)

    grouped = df.groupby("filename")
    for filename, group in grouped:
        path = os.path.join(images_dir, filename)
        if not os.path.exists(path):
            continue
        with tf.io.gfile.GFile(path, "rb") as fid:
            encoded_image = fid.read()
        image_format = b'jpg'
        image_tensor = tf.io.decode_jpeg(encoded_image)
        height, width = image_tensor.shape[:2]

        xmins, xmaxs, ymins, ymaxs, classes_text, classes = [], [], [], [], [], []
        for _, row in group.iterrows():
            xmins.append(row["xmin"] / width)
            xmaxs.append(row["xmax"] / width)
            ymins.append(row["ymin"] / height)
            ymaxs.append(row["ymax"] / height)
            classes_text.append(row["class"].encode("utf8"))
            classes.append(label_map_dict[row["class"]])

        tf_example = tf.train.Example(features=tf.train.Features(feature={
            'image/height': dataset_util.int64_feature(height),
            'image/width': dataset_util.int64_feature(width),
            'image/filename': dataset_util.bytes_feature(filename.encode('utf8')),
            'image/source_id': dataset_util.bytes_feature(filename.encode('utf8')),
            'image/encoded': dataset_util.bytes_feature(encoded_image),
            'image/format': dataset_util.bytes_feature(image_format),
            'image/object/bbox/xmin': dataset_util.float_list_feature(xmins),
            'image/object/bbox/xmax': dataset_util.float_list_feature(xmaxs),
            'image/object/bbox/ymin': dataset_util.float_list_feature(ymins),
            'image/object/bbox/ymax': dataset_util.float_list_feature(ymaxs),
            'image/object/class/text': dataset_util.bytes_list_feature(classes_text),
            'image/object/class/label': dataset_util.int64_list_feature(classes),
        }))
        writer.write(tf_example.SerializeToString())

    writer.close()
    print(f"✅ {folder_name}.record created.")

if __name__ == "__main__":
    label_map_dict = load_label_map(LABEL_MAP_PATH)
    for split in ["train", "valid", "test"]:
        create_tf_record(split, label_map_dict)
