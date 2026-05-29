# Processed Data

运行 `code/prepare_data.py` 后产生的 YOLO 格式训练数据示例。

## 处理流程

原始数据为 XML + PNG 格式：
- XML 文件（UTF-16 编码）包含 `<page>` → `<text>` → `<text_row>` → `<chunk>` → `<char>` 层级结构
- 每个 `<char>` 元素包含 `position` 属性（字符的边界框坐标）和字符文本

处理步骤：
1. 解析 XML 提取每个字符的边界框
2. 支持两种坐标格式：`x1,y1,x2,y2` 和 `x1,y1;x2,y2;x3,y3;...`（多边形）
3. 将坐标归一化为 YOLO 格式：`class_id cx cy w h`（均归一化到 [0,1]）
4. 按 8:2 比例划分为训练集和验证集
5. 输出 `data.yaml` 配置文件

## 输出结构

```
processed_data/
  ├── train/
  │   ├── images/      ← PNG 格式的训练图像
  │   └── labels/      ← YOLO 格式的标注文件
  ├── val/
  │   ├── images/      ← PNG 格式的验证图像
  │   └── labels/      ← YOLO 格式的标注文件
  └── data.yaml        ← YOLO 数据集配置
```

每个标注文件（.txt）与图像文件（.png）同名，每行一个字符目标：
```
0 cx cy w h
```

其中 `0` 为类别 ID（单类检测，`character`），坐标值归一化到 [0,1]。

## 数据增强

训练时使用的数据增强（在 YOLO 训练配置中指定）：
- Mosaic 增强（前 5 个 epoch 后关闭）
- 随机仿射变换
- 色彩抖动

## 示例

- `ZHJWD000009-000001-JICHENG001103.png` — 原始图像
- `ZHJWD000009-000001-JICHENG001103.txt` — 对应的 YOLO 标注
