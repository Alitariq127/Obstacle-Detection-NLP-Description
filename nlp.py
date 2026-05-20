DANGER_CLASSES  = {
    'Car', 'Bike', 'Motorcycle', 'Truck', 'Bus'
}

CAUTION_CLASSES = {
    'Person', 'Dog', 'Stairs', 'Traffic Cone',
    'Manhole', 'Dustbin', 'Bench', 'Chair',
    'Guard rail', 'Electrical Pole', 'Tree',
    'Fire hydrant', 'Teraffic Barrel',
    'Traffic sign', 'Pedestrian crosswalk',
    'Plant Pot', 'Electrical Box', 'Bicycle Rack'
}


def estimate_distance(box_area: float, frame_area: float) -> str:
    ratio = box_area / frame_area
    if ratio > 0.08:   return 'very close'   # was 0.15 — much more sensitive now
    elif ratio > 0.03: return 'nearby'        # was 0.06
    elif ratio > 0.01: return 'at moderate distance'  # was 0.02
    else:              return 'far away'


def get_position(cx: float, frame_w: int) -> str:
    if cx < frame_w * 0.33:   return 'on the left'
    elif cx < frame_w * 0.66: return 'directly ahead'
    else:                      return 'on the right'


def parse_detections(yolo_result, frame_h: int, frame_w: int) -> list:
    detections = []
    names      = yolo_result.names
    frame_area = frame_h * frame_w

    for box in yolo_result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        label = names[int(box.cls[0])]  # no .lower()
        confidence = float(box.conf[0])
        box_area   = (x2 - x1) * (y2 - y1)
        cx         = (x1 + x2) / 2

        detections.append({
            'label'     : label,
            'confidence': round(confidence, 2),
            'distance'  : estimate_distance(box_area, frame_area),
            'position'  : get_position(cx, frame_w)
        })

    return sorted(detections, key=lambda x: x['confidence'], reverse=True)


def describe_scene(detections: list) -> dict:
    if not detections:
        return {
            'description':  'No obstacles detected. The path appears clear.',
            'danger_level': 'SAFE',
            'advice':       'You may proceed normally.',
            'objects':      ''
        }

    counts = {}
    for d in detections:
        counts[d['label']] = counts.get(d['label'], 0) + 1
    objects_str = ', '.join(
        f"{n} {lbl}{'s' if n > 1 else ''}" for lbl, n in counts.items()
    )

    top     = detections[:3]
    parts   = [f"a {d['label']} {d['position']} ({d['distance']})"
               for d in top]
    spatial = '; '.join(parts)

    close_labels    = {d['label'] for d in detections
                       if d['distance'] in ('very close', 'nearby')}
    all_labels      = {d['label'] for d in detections}
    vehicle_count   = sum(1 for d in detections if d['label'] in DANGER_CLASSES)
    has_close_human = any(d['label'] in CAUTION_CLASSES
                          and d['distance'] in ('very close', 'nearby')
                          for d in detections)

    # Strict danger logic
    if any(l in DANGER_CLASSES for l in close_labels):
        level  = 'DANGER'
        advice = 'Stop immediately — a vehicle is very close.'
    elif vehicle_count >= 2:
        level  = 'DANGER'
        advice = 'Multiple vehicles detected — high risk environment.'
    elif any(l in DANGER_CLASSES for l in all_labels) and has_close_human:
        level  = 'DANGER'
        advice = 'Vehicle and person detected close by — stop immediately.'
    elif any(l in DANGER_CLASSES for l in all_labels):
        level  = 'CAUTION'
        advice = 'Proceed with caution — vehicle detected.'
    elif has_close_human:
        level  = 'CAUTION'
        advice = 'Person or obstacle very close — slow down.'
    elif any(l in CAUTION_CLASSES for l in all_labels):
        level  = 'CAUTION'
        advice = 'Be careful — obstacles detected nearby.'
    else:
        level  = 'SAFE'
        advice = 'Path looks manageable. Stay alert.'

    return {
        'description':  f'Detected: {spatial}.',
        'danger_level': level,
        'advice':       advice,
        'objects':      objects_str
    }