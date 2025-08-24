import cv2
import os
import re
import argparse
from ultralytics import YOLO
from ocr_implementation import LicensePlateRecognizer

# ---------------- Helper ----------------
def clean_plate_text(text):
    """Keep only uppercase letters + digits."""
    return re.sub(r'[^A-Z0-9]', '', text.upper())

def annotate_frame(frame, results, ocr_model):
    annotated = frame.copy()
    plate_texts = []

    for i, box in enumerate(results[0].boxes.xyxy.cpu().numpy().astype(int)):
        x1, y1, x2, y2 = box
        cropped_plate = frame[y1:y2, x1:x2]

        temp_file = f"temp_plate_{i}.jpg"
        cv2.imwrite(temp_file, cropped_plate)

        plates = ocr_model.run(temp_file)
        os.remove(temp_file)

        if isinstance(plates, list) and len(plates) > 0:
            plate_text = clean_plate_text(plates[0])
        else:
            plate_text = "UNKNOWN"

        plate_texts.append(plate_text)

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw filled label background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.9
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(plate_text, font, font_scale, thickness)

        cv2.rectangle(
            annotated,
            (x1, y1 - text_h - 10),
            (x1 + text_w + 10, y1),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            annotated,
            plate_text,
            (x1 + 5, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )

    return annotated, plate_texts


# ---------------- Image Pipeline ----------------
def process_image(image_path, yolo_model, ocr_model, conf, output_dir, display_width, show=True):
    img = cv2.imread(image_path)
    results = yolo_model.predict(source=img, conf=conf, verbose=False)
    annotated_img, plate_texts = annotate_frame(img, results, ocr_model)

    # Save output image
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, os.path.basename(image_path))
        cv2.imwrite(out_path, annotated_img)
        print(f"Saved annotated image at: {out_path}")

    # Resize for display
    if show:
        if display_width:
            h, w = annotated_img.shape[:2]
            scale = display_width / w
            display_img = cv2.resize(annotated_img, (display_width, int(h * scale)))
        else:
            display_img = annotated_img

        cv2.imshow("ALNPR Result", display_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ---------------- Video Pipeline ----------------
def process_video(video_path, yolo_model, ocr_model, conf, output_dir, display_width):
    if video_path == "webcam":
        cap = cv2.VideoCapture(0)  # open default webcam
    else:
        cap = cv2.VideoCapture(video_path)

    out = None
    if output_dir and video_path != "webcam":
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, "annotated_" + os.path.basename(video_path))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, cap.get(cv2.CAP_PROP_FPS),
                              (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        print(f"Saving annotated video at: {out_path}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo_model.predict(source=frame, conf=conf, verbose=False)
        annotated_frame, plates = annotate_frame(frame, results, ocr_model)

        # Resize for display
        if display_width:
            h, w = annotated_frame.shape[:2]
            scale = display_width / w
            display_frame = cv2.resize(annotated_frame, (display_width, int(h * scale)))
        else:
            display_frame = annotated_frame

        cv2.imshow("ALNPR Video", display_frame)
        if out:
            out.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()



# ---------------- Folder Pipeline ----------------
def process_folder(folder_path, yolo_model, ocr_model, conf, output_dir, display_width):
    if not output_dir:
        raise ValueError("You must provide --output_dir when using --folder")
    
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(exts)]

    if not files:
        print("No images found in folder.")
        return

    for img_file in files:
        img_path = os.path.join(folder_path, img_file)
        process_image(img_path, yolo_model, ocr_model, conf, output_dir, display_width, show=False)

    print(f"Processed {len(files)} images from folder: {folder_path}")


# ---------------- Main ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automatic License Plate Recognition (YOLO + OCR)")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--video", type=str, help="Path to input video")
    parser.add_argument("--folder", type=str, help="Path to folder of images")
    parser.add_argument("--weights", type=str, default="model/best.pt", help="Path to YOLO model weights")
    parser.add_argument("--device", type=str, default="cpu", choices=["cuda", "cpu"], help="Device to run on")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--output_dir", type=str, default=None, help="Folder to save annotated results")
    parser.add_argument("--display_width", type=int, default=960, help="Resize width for display window (0 = no resize)")

    args = parser.parse_args()

    # Load models once
    yolo_model = YOLO(args.weights)
    ocr_model = LicensePlateRecognizer(
        hub_ocr_model="global-plates-mobile-vit-v2-model",
        device=args.device
    )

    if args.image:
        process_image(args.image, yolo_model, ocr_model, args.conf, args.output_dir, args.display_width)
    elif args.video:
        process_video(args.video, yolo_model, ocr_model, args.conf, args.output_dir, args.display_width)
    elif args.folder:
        process_folder(args.folder, yolo_model, ocr_model, args.conf, args.output_dir, args.display_width)
    else:
        print("❌ Please provide --image, --video, or --folder")
