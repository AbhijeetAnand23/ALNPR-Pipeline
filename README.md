# Automatic License Plate Recognition (ALNPR) System

## Overview

This project implements an Automatic License Plate Recognition (ALNPR)
system that combines YOLOv8 for license plate detection with a
pre-trained OCR model from [Fast Plate OCR](https://github.com/ankandrew/fast-plate-ocr/blob/master/fast_plate_ocr/inference/plate_recognizer.py) for text recognition.
The system can process images, videos (including webcam feed), and
folders of images to detect and recognize license plates in real-time.

## Project Structure
```
ALNPR/
├── alnpr.py                # Main pipeline script
├── ocr_implementation.py   # OCR model for license plate recognition
├── model/
│   └── best.pt             # Trained YOLOv8 model weights
├── data.yaml               # YOLO dataset configuration
├── train.ipynb             # Training notebook
├── ocr_testing.ipynb       # Testing for finalizing OCR Model
├── requirements.txt        # Python dependencies
└── README.md
```
## License Plate Detection - Model Training

### Dataset

The model was trained on the **CCPD2020** (Chinese City Parking Dataset
2020) which contains over 250,000 images of vehicles with license plates
in various conditions (different weather, lighting, angles, and
occlusions).

### Training Configuration

The YOLOv8-nano model was trained with the following parameters:

``` python
model = YOLO("yolov8n.pt")
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    name="ccpd_plate_detection",
    device=0  # Using GPU
)
```

### Training Details

-   **Model**: YOLOv8-nano (lightweight version suitable for real-time
    applications)
-   **Epochs**: 50
-   **Image Size**: 640×640 pixels
-   **Batch Size**: 16
-   **Device**: GPU (CUDA)


### Performance Evaluation

The model achieved excellent performance on the test set:

    Class     Images  Instances      Box(P)          R      mAP50  mAP50-95
    all         5006       5006       0.999      0.979      0.989     0.881

**Key Metrics:** 
- **Precision (P)**: 0.999 - Extremely low false positive rate 
- **Recall (R)**: 0.979 - High detection rate of actual license plates
- **mAP50**: 0.989 - Excellent accuracy at 0.5 IoU threshold
 - **mAP50-95**: 0.881 - Strong performance across various IoU thresholds

These results indicate the model is highly accurate and reliable for
license plate detection.

## OCR Implementation

The Optical Character Recognition (OCR) component uses the **Fast Plate
OCR** library from <https://github.com/ankandrew/fast-plate-ocr>, which
provides:

### Key Features of Fast Plate OCR:

-   **Pre-trained Models**: Includes specialized models for license
    plate recognition
-   **Mobile Optimization**: Vision Transformer-based models optimized
    for mobile devices
-   **Global Support**: Designed to work with license plates from
    various regions
-   **High Accuracy**: State-of-the-art performance on license plate
    text recognition

<!-- ### Model Details:

The system uses the "global-plates-mobile-vit-v2-model" which is: 
-Based on Vision Transformer architecture 
- Optimized for mobile deployment 
- Trained on diverse global license plate datasets 
- Capable of handling various plate formats and styles -->

### OCR Pipeline:

1.  Receives cropped license plate images from the detection model
2.  Processes each plate through the Fast Plate OCR model
3.  Cleans the recognized text to remove special characters and ensure consistency
4.  Returns the standardized license plate text

## Main Pipeline (alnpr.py)

### Functionality

The main pipeline offers three processing modes: 
1. **Image Processing**: Single image analysis with optional display and saving
2. **Video Processing**: Video file or webcam feed processing with real-time annotation
3. **Folder Processing**: Batch processing of all images in a folder

### Key Components

#### 1. Helper Functions

-   clean_plate_text(): Filters text to keep only uppercase letters and
    digits
-   annotate_frame(): Draws bounding boxes and labels on detected
    license plates

#### 2. Image Processing Pipeline

-   Loads input image
-   Runs YOLO detection
-   Crops detected plates
-   Performs OCR on each plate using Fast Plate OCR
-   Annotates image with results
-   Saves and/or displays output

#### 3. Video Processing Pipeline

-   Handles both video files and webcam input
-   Processes frames in real-time
-   Optional saving of annotated video
-   Press 'q' to quit during processing

#### 4. Folder Processing Pipeline

-   Batch processes all images in a folder
-   Supports common image formats (.jpg, .jpeg, .png, .bmp, .webp)
-   Requires output directory for results

### Usage

``` bash
# Process a single image
python alnpr.py --image path/to/image.jpg --output_dir results/ --display_width 960

# Process a video file
python alnpr.py --video path/to/video.mp4 --output_dir results/ --display_width 960

# Process webcam feed
python alnpr.py --video webcam --display_width 960

# Process a folder of images
python alnpr.py --folder path/to/images/ --output_dir results/
```

### Command Line Arguments

-   --image: Path to input image
-   --video: Path to input video or "webcam" for live feed
-   --folder: Path to folder containing images
-   --weights: Path to YOLO model weights (default: "model/best.pt")
-   --device: Device to run on ("cuda" or "cpu", default: "cpu")
-   --conf: YOLO confidence threshold (default: 0.25)
-   --output_dir: Folder to save annotated results
-   --display_width: Resize width for display window (0 = no resize,
    default: 960)

## Installation and Setup

1.  Clone the repository
2.  Install dependencies:

``` bash
   pip install requirements.txt
```

3.  Download the trained model weights or train your own using train.ipynb
4.  Download the [OCR](https://github.com/ankandrew/fast-plate-ocr/blob/master/fast_plate_ocr/inference/plate_recognizer.py) pre-trained model file.
4.  Run the pipeline with desired arguments

## Performance Considerations

-   For real-time applications, use the YOLOv8-nano model with GPU
    acceleration
-   The Fast Plate OCR model is optimized for mobile devices, making it
    efficient on various hardware
-   Adjust the confidence threshold (--conf) based on your
    precision/recall requirements
-   For batch processing, folder mode is more efficient than processing
    images individually

## Applications

This ALNPR system can be used for: -
- Parking management systems
- Traffic monitoring and enforcement
- Toll collection systems 
- Security and surveillance
- Vehicle access control

## Acknowledgments

-   **YOLOv8**: For the object detection framework
    ([Ultralytics](https://github.com/ultralytics/ultralytics))
-   **Fast Plate OCR**: For the pre-trained license plate recognition
    model ([GitHub](https://github.com/ankandrew/fast-plate-ocr))
-   **CCPD2020 Dataset**: For providing the training data for license
    plate detection

