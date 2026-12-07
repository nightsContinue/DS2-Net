import argparse
import json
import os
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--anno_json', type=str, required=True, help='annotation json path')
    parser.add_argument('--pred_json', type=str, required=True, help='prediction json path')
    return parser.parse_known_args()[0]


def load_and_fix_predictions(anno, pred_json):
    """加载并自动修正预测文件"""

    # 首先尝试直接加载
    try:
        return anno.loadRes(pred_json)
    except AssertionError as e:
        print(f"检测到ID不匹配: {e}")
        print("正在自动修正预测文件中的image_id...")

        # 创建文件名(stem)到COCO数字ID的映射
        filename_to_id = {}
        fullname_to_id = {}
        for img_id in anno.getImgIds():
            img_info = anno.loadImgs(img_id)[0]
            stem = os.path.splitext(img_info['file_name'])[0]
            filename_to_id[stem] = img_id
            fullname_to_id[img_info['file_name']] = img_id

        # 加载原始预测文件
        with open(pred_json, 'r') as f:
            pred_data = json.load(f)

        # 收集诊断信息
        pred_ids = set()
        pred_filenames = set()
        has_filename_field = 'file_name' in pred_data[0] if pred_data else False

        for p in pred_data[:5]:
            pred_ids.add(str(p['image_id']))
            if has_filename_field:
                pred_filenames.add(p.get('file_name', ''))

        print(f"  标注图片数: {len(filename_to_id)}")
        print(f"  预测条目数: {len(pred_data)}")

        # 策略1: 用image_id(字符串)直接匹配文件名stem
        fixed_predictions = []
        for pred in pred_data:
            original_id = str(pred['image_id'])
            if original_id in filename_to_id:
                fixed_pred = pred.copy()
                fixed_pred['image_id'] = filename_to_id[original_id]
                fixed_predictions.append(fixed_pred)
        matched_by_id = len(fixed_predictions)

        # 策略2: 如果策略1匹配太少，尝试用pred中的file_name字段匹配
        matched_by_fname = 0
        if matched_by_id == 0 and has_filename_field:
            print("  策略1匹配0条，尝试用预测的file_name字段匹配...")
            fixed_predictions = []
            for pred in pred_data:
                fname = pred.get('file_name', '')
                if not fname:
                    continue
                stem = os.path.splitext(fname)[0]
                if stem in filename_to_id:
                    fixed_pred = pred.copy()
                    fixed_pred['image_id'] = filename_to_id[stem]
                    fixed_predictions.append(fixed_pred)
                elif fname in fullname_to_id:
                    fixed_pred = pred.copy()
                    fixed_pred['image_id'] = fullname_to_id[fname]
                    fixed_predictions.append(fixed_pred)
            matched_by_fname = len(fixed_predictions)

        if len(fixed_predictions) == 0:
            print(f"\n{'='*60}")
            print(f"错误: 预测文件和标注文件的图片完全不匹配！")
            print(f"  标注图片stem示例: {list(filename_to_id.keys())[:5]}")
            print(f"  预测image_id示例: {list(pred_ids)[:5]}")
            if pred_filenames:
                print(f"  预测file_name示例: {list(pred_filenames)[:5]}")
            print(f"\n  可能原因:")
            print(f"  1. 预测文件和标注文件来自不同的数据集划分(如train vs val)")
            print(f"  2. 请检查 --pred_json 和 --anno_json 参数是否正确")
            print(f"{'='*60}")
            raise SystemExit("无法继续评估: 预测与标注无交集图片")

        # 保存临时修正文件
        temp_path = 'temp_fixed_predictions.json'
        with open(temp_path, 'w') as f:
            json.dump(fixed_predictions, f)

        print(f"已修正 {len(fixed_predictions)}/{len(pred_data)} 个预测 "
              f"(策略1: {matched_by_id}, 策略2: {matched_by_fname})")
        pred = anno.loadRes(temp_path)
        os.remove(temp_path)  # 清理临时文件
        return pred


if __name__ == '__main__':
    opt = parse_opt()
    anno_json = opt.anno_json
    pred_json = opt.pred_json

    anno = COCO(anno_json)
    pred = load_and_fix_predictions(anno, pred_json)

    eval = COCOeval(anno, pred, 'bbox')
    eval.evaluate()
    eval.accumulate()
    eval.summarize()