import os
import cv2
import json
import datetime
from tqdm import tqdm
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--classes", nargs="+", required=True, help="Class names in YOLO label index order")
parser.add_argument('--image_path', required=True, type=str, help="path of images")
parser.add_argument('--label_path', required=True, type=str, help="path of labels .txt")
parser.add_argument('--save_path', type=str, required=True,
                    help="if not split the dataset, give a path to a json file")
arg = parser.parse_args()


def yolo2coco(arg):
    print("Loading data from ", arg.image_path, arg.label_path)

    assert os.path.exists(arg.image_path)
    assert os.path.exists(arg.label_path)

    originImagesDir = arg.image_path
    originLabelsDir = arg.label_path
    indexes = os.listdir(originImagesDir)

    # 创建完整的COCO格式数据集结构
    dataset = {
        'info': {
            'description': 'TT100K Dataset',
            'url': '',
            'version': '1.0',
            'year': 2021,
            'contributor': '',
            'date_created': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        'licenses': [{
            'url': '',
            'id': 1,
            'name': 'Unknown'
        }],
        'categories': [],
        'images': [],
        'annotations': []
    }

    for i, cls in enumerate(arg.classes, 1):
        dataset['categories'].append({'id': i, 'name': cls, 'supercategory': 'mark'})

    ann_id_cnt = 0
    img_id_cnt = 0

    for k, index in enumerate(tqdm(indexes)):
        if not index.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        txtFile = f'{index[:index.rfind(".")]}.txt'
        stem = index[:index.rfind(".")]

        try:
            im = cv2.imread(os.path.join(originImagesDir, index))
            height, width, _ = im.shape
        except Exception as e:
            print(f'{os.path.join(originImagesDir, index)} read error.\nerror:{e}')
            continue

        # 添加图像信息，使用数字ID而不是字符串
        dataset['images'].append({
            'file_name': index,
            'id': img_id_cnt,  # 使用数字ID而不是字符串
            'width': width,
            'height': height,
            'license': 1,
            'flickr_url': '',
            'coco_url': '',
            'date_captured': ''
        })

        if not os.path.exists(os.path.join(originLabelsDir, txtFile)):
            img_id_cnt += 1
            continue

        with open(os.path.join(originLabelsDir, txtFile), 'r') as fr:
            labelList = fr.readlines()
            for label in labelList:
                label = label.strip().split()
                if len(label) < 5:
                    continue

                x = float(label[1])
                y = float(label[2])
                w = float(label[3])
                h = float(label[4])

                # convert x,y,w,h to x1,y1,x2,y2
                x1 = (x - w / 2) * width
                y1 = (y - h / 2) * height
                x2 = (x + w / 2) * width
                y2 = (y + h / 2) * height

                cls_id = int(label[0]) + 1  # YOLO 0-index -> COCO 1-index
                bbox_width = max(0, x2 - x1)
                bbox_height = max(0, y2 - y1)

                dataset['annotations'].append({
                    'id': ann_id_cnt,
                    'image_id': img_id_cnt,  # 使用数字ID
                    'category_id': cls_id,
                    'bbox': [x1, y1, bbox_width, bbox_height],
                    'area': bbox_width * bbox_height,
                    'iscrowd': 0,
                    'segmentation': [[x1, y1, x2, y1, x2, y2, x1, y2]]
                })
                ann_id_cnt += 1

        img_id_cnt += 1

    # 保存结果
    with open(arg.save_path, 'w') as f:
        json.dump(dataset, f, indent=2)
        print('Save annotation to {}'.format(arg.save_path))


if __name__ == "__main__":
    yolo2coco(arg)