from ultralytics import YOLO
from PIL import Image as PILImage
import numpy as np
from nlp import parse_detections, describe_scene
from database import log_detection

detector = YOLO('best.pt')


def run_pipeline(image_input, conf: float = 0.45) -> dict:
    """
    Accepts: file path (str) OR numpy array OR PIL Image
    Returns: annotated image + all NLP outputs
    """
    # Normalise input
    if isinstance(image_input, str):
        img = PILImage.open(image_input).convert('RGB')
    elif isinstance(image_input, np.ndarray):
        img = PILImage.fromarray(image_input)
    else:
        img = image_input

    arr  = np.array(img)
    h, w = arr.shape[:2]

    # 1. Detect
    yolo_out = detector(img, conf=conf)[0]

    # 2. Parse
    dets = parse_detections(yolo_out, h, w)

    # 3. NLP
    nlp_out = describe_scene(dets)

    # 4. Log
    log_detection(nlp_out, num_objects=len(dets))

    # 5. Annotated image
    annotated = PILImage.fromarray(yolo_out.plot())

    return {
        'annotated_image': annotated,
        'description'    : nlp_out['description'],
        'danger_level'   : nlp_out['danger_level'],
        'advice'         : nlp_out['advice'],
        'objects'        : nlp_out['objects'],
        'count'          : len(dets)
    }