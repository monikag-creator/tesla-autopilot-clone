# Tesla Autopilot Clone - Real-Time Object Detection

A real-time object detection system for road scenes, inspired by Tesla Autopilot's vision system. It detects cars, people, motorcycles, buses, trucks, traffic lights and stop signs using a pretrained YOLOv8n model (a CNN-based detector) and OpenCV.

## Live Demo
Watch the demo video: https://lnkd.in/p/dzdUJFk4

![Detection Output](tesla_autopilot_clone/detection_output.png.png)

## Problem Statement
A self-driving system must understand its surroundings before it can act. From a camera feed, it has to find and locate vehicles, pedestrians and road signs in real time, even in crowded scenes with overlapping objects, and without expensive hardware. This project builds a small version of that first step: detecting what is around the car, at near real-time speed, on a laptop CPU.

## Tech Stack
- **Language:** Python
- **Deep Learning:** PyTorch, Ultralytics YOLOv8
- **Model Architecture:** YOLOv8n (CNN-based, single-pass detector) with transfer learning from COCO weights
- **Computer Vision:** OpenCV
- **Data Handling:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn

## Approach
1. Used a **pretrained YOLOv8n** model (COCO, 80 classes) as the detector, and filtered the output to 9 driving-relevant classes.
2. Built a live detection script that reads a webcam, video or image, draws colour-coded boxes with confidence scores, and shows a HUD with inference time, FPS and object count.
3. Ran data quality checks on COCO128 in a notebook: missing values, duplicate rows and images, corrupt files, invalid boxes, outliers (IQR) and feature correlation.
4. Did EDA and found heavy class imbalance (254x: person 254 vs bear 1).
5. Split the data 80/20 (102 train, 26 validation) and **fine-tuned for 5 epochs** on CPU.
6. Evaluated before vs after training using Precision, Recall, F1 and mAP.
7. Shared the project with a demo video on LinkedIn.

## Business Solution
Detection like this is the first building block of driver-assistance and smart-traffic systems, for example collision warnings, pedestrian detection, traffic monitoring and dashcam analysis. This project is a learning prototype, not a production system. A real system would need driving-specific training data, tracking and multiple cameras.

## Results
| Measurement | Value |
|---|---|
| Inference time (live, CPU) | about 52-62 ms per frame |
| Speed | about 16-19 FPS (Intel i5-12500H, no GPU) |
| Model size | 3.15M parameters, 8.7 GFLOPs |

Notebook evaluation on 26 validation images (COCO128):

| | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Pretrained (before) | 0.577 | 0.720 | 0.641 | 0.741 | 0.580 |
| Fine-tuned (after 5 epochs) | 0.602 | 0.709 | 0.651 | 0.715 | 0.561 |

Fine-tuning did not give a meaningful gain. The dataset is tiny, and COCO128 images were already part of the pretrained model's training data.

**Data checks:** 0 duplicates, 0 corrupt images, 0 invalid boxes, 2 unlabeled images.

## Limitations
- Small and distant objects are often missed.
- Sometimes only the rider of a motorcycle is boxed.
- Metrics come from a small validation set, so they are indicative only.

## Future Work
Fine-tune on BDD100K or KITTI, add object tracking (ByteTrack), lane detection, and use a larger model with a GPU.

## How to Run
```bash
git clone https://github.com/monikag-creator/tesla-autopilot-clone.git
cd tesla-autopilot-clone/tesla_autopilot_clone
pip install -r requirements.txt
python -m src.detect --source 0                # webcam
python -m src.detect --source video.mp4        # video file
python -m src.detect --source image.jpg        # image
```
Press `q` to quit. Annotated output is saved in the `output/` folder.

## Author
**Monika G** - [LinkedIn](https://www.linkedin.com/in/monika-g-4a2904388) | [GitHub](https://github.com/monikag-creator)
