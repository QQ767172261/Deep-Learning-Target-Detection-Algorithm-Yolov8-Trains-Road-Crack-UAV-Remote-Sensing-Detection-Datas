深度学习目标检测算法Yolov8训练道路裂缝无人机遥感检测数据集模型，识别遥感状态下的道路裂缝检测  VOC如何转Yolo
以下文字及代码仅供参考。
@[toc]

遥感类_道路裂缝无人机遥感检测数据集
共2446张，voc格式，训练集1561，验证集391，测试集488。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c96bcadec16248dab25858f439b28627.png)

6类：鳄鱼裂、纵裂、斜裂、坑洞、修补、横裂
标注： Alligator crack、Longitudinal crack、Oblique crack、Pothole、Repair、Transverse crack
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a67e68de66cf427b8f4754d775db4956.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/74549d5a451d4b2a813638b4f793e2ba.png)
从安装依赖到运行GUI应用程序的详细代码示例。基于YOLOv8
来实现道路裂缝无人机遥感检测任务。

---

### **1. 安装依赖**

首先确保你已经安装了必要的Python库：

```bash
pip install ultralytics matplotlib opencv-python-headless numpy
```

- `ultralytics`: 用于加载和训练YOLO模型。
- `matplotlib` 和 `opencv-python-headless`: 用于图像处理和可视化。
- `numpy`: 数据处理。

---

### **2. 准备数据集**

#### 数据集转换：VOC格式 → YOLO格式

VOC格式的标注文件是XML格式，而YOLO需要TXT格式的标注文件。以下是转换脚本：

```python
import os
import xml.etree.ElementTree as ET

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def convert_annotation(xml_file, output_file, classes):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(output_file, 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
                 float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert((w, h), b)
            out_file.write(f"{cls_id} {' '.join(map(str, bb))}\n")

# 配置路径和类别
classes = ['Alligator crack', 'Longitudinal crack', 'Oblique crack', 'Pothole', 'Repair', 'Transverse crack']
xml_dir = './path/to/voc/annotations'
output_dir = './path/to/yolo/labels'

os.makedirs(output_dir, exist_ok=True)

for xml_file in os.listdir(xml_dir):
    if xml_file.endswith('.xml'):
        convert_annotation(os.path.join(xml_dir, xml_file),
                           os.path.join(output_dir, xml_file.replace('.xml', '.txt')),
                           classes)
```

#### 创建`data.yaml`配置文件

创建一个`data.yaml`文件，描述数据集路径和类别信息：

```yaml
train: ./path/to/train/images
val: ./path/to/val/images
test: ./path/to/test/images

nc: 6
names: ['Alligator crack', 'Longitudinal crack', 'Oblique crack', 'Pothole', 'Repair', 'Transverse crack']
```

---

### **3. 配置YOLOv8并训练模型**

#### 加载YOLOv8模型并开始训练

```python
from ultralytics import YOLO

# 加载YOLOv8模型
model = YOLO('yolov8n.yaml')  # 或者使用预训练权重：'yolov8n.pt'

# 开始训练
results = model.train(data='./path/to/data.yaml',
                      epochs=100,
                      imgsz=640,  # 输入图像大小
                      batch=16)   # 批次大小
```

#### 模型评估

训练完成后，可以对验证集进行评估：

```python
metrics = model.val()  # 使用验证集评估模型
print(f"Validation mAP: {metrics.box.map}")
```

---

### **4. 推理代码**

编写推理代码，用于检测单张图片中的裂缝：

```python
from PIL import Image
import cv2
import torch

def detect_image(image_path, model):
    results = model.predict(source=image_path, save=False)  # 进行推理
    image = cv2.imread(image_path)
    for pred in results:
        boxes = pred.boxes.xyxy.cpu().numpy()
        cls_ids = pred.boxes.cls.cpu().numpy()
        for box, cls_id in zip(boxes, cls_ids):
            x1, y1, x2, y2 = map(int, box)
            label = f'{pred.names[int(cls_id)]}'
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return image

# 示例用法
image_path = './path/to/test/image.jpg'
model = YOLO('./path/to/best.pt')  # 加载训练好的模型
detected_image = detect_image(image_path, model)
cv2.imshow('Detected Image', detected_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

### **5. 构建GUI应用程序**

使用Tkinter构建一个简单的GUI应用程序，用于选择图片并展示检测结果：

```python
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO

class App:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)

        self.canvas = tk.Canvas(window, width=640, height=480)
        self.canvas.pack()

        self.btn_select_img = tk.Button(window, text="选择图片", width=50, command=self.select_image)
        self.btn_select_img.pack(anchor=tk.CENTER, expand=True)

        # 加载模型
        self.model = YOLO('./path/to/best.pt')

        self.window.mainloop()

    def select_image(self):
        path = filedialog.askopenfilename()
        if len(path) > 0:
            image = cv2.imread(path)
            predictions = self.model.predict(source=path, save=False)
            for pred in predictions:
                boxes = pred.boxes.xyxy.cpu().numpy()
                cls = pred.boxes.cls.cpu().numpy()
                for box, c in zip(boxes, cls):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(image, f'{pred.names[int(c)]}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            self.show_image(image)

    def show_image(self, img):
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.canvas.imgtk = imgtk  # 防止被垃圾回收
        self.canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)

root = tk.Tk()
App(root, "道路裂缝检测")
```

---

### **6. 运行**

1. 确保所有路径和参数正确无误。
2. 运行上述代码，启动GUI应用程序。
3. 在GUI中选择一张测试图片，程序会自动检测裂缝并显示结果。

---

### **总结**

以上是从安装依赖、准备数据集、配置YOLOv8、训练模型、评估模型、推理代码到构建GUI应用程序的完整流程。请根据实际需求调整路径、参数和代码细节。

仅供同学参考。
