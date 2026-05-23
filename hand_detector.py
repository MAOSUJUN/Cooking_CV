"""
HandDetector using MediaPipe Hands.
Keeps the same interface as the original OpenCV-based implementation
so that data_collector.py and predict.py work without any changes.
"""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


class ContourWrapper:
    """Wrapper class to hold contour data with hand_info attribute."""
    def __init__(self, contour_array):
        self.contour = contour_array
        self.hand_info = None


class HandDetector:
    """
    Hand detection using MediaPipe Hands.
    Provides the same methods as the original OpenCV implementation:
      - detect_hands(frame)        -> returns contour-like list for compatibility
      - get_hand_bounding_box()     -> returns [(x1,y1,x2,y2), ...]
      - extract_hand_region()       -> crops the hand region from frame
      - draw_landmarks()            -> draws MediaPipe hand landmarks
      - draw_bounding_box()          -> draws a rectangle with optional label
      - close()                      -> releases resources
    """

    def __init__(
        self,
        static_image_mode=False,
        max_hands=2,
        detection_confidence=0.5,
        tracking_confidence=0.5,
    ):
        """
        Args:
            static_image_mode: If True, runs detection on every frame (slower but more accurate
                               for separate images). If False, tracks hands across frames (faster).
            max_hands: Maximum number of hands to detect.
            detection_confidence: Minimum confidence for hand detection to succeed.
            tracking_confidence: Minimum confidence for hand landmark tracking.
        """
        self._hand_colours = [
            (80, 200, 120),   # green
            (200, 120, 80),   # orange
            (120, 120, 220),  # purple
            (220, 220, 80),   # yellow
        ]

        self._last_results: list[dict] = []
        self._last_contours = []

        self.running_mode = VisionRunningMode.IMAGE if static_image_mode else VisionRunningMode.VIDEO
        
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
            running_mode=self.running_mode,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        
        self.detector = HandLandmarker.create_from_options(options)
        self.frame_count = 0

        self._connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def _get_handedness_label(self, handedness_list, idx):
        if handedness_list and idx < len(handedness_list):
            return handedness_list[idx][0].category_name
        return "Unknown"

    def detect_hands(self, frame):
        """
        Detect hands in the given frame.

        Args:
            frame: BGR image (numpy array, shape HxWx3) from OpenCV.

        Returns:
            A list of ContourWrapper objects that behave like numpy arrays
            for compatibility with OpenCV functions. Each wrapper has:
                - contour: the numpy array for OpenCV operations
                - hand_info: dict containing bbox, handedness, landmarks, color
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.running_mode == VisionRunningMode.VIDEO:
            timestamp = self.frame_count * 1000 // 30
            result = self.detector.detect_for_video(mp_image, timestamp)
        else:
            result = self.detector.detect(mp_image)
        
        self.frame_count += 1

        self._last_results = []
        wrapped_contours = []

        if not result.hand_landmarks:
            return wrapped_contours

        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            h, w = frame.shape[:2]

            x_coords = [lm.x for lm in hand_landmarks]
            y_coords = [lm.y for lm in hand_landmarks]
            x_min = min(x_coords)
            x_max = max(x_coords)
            y_min = min(y_coords)
            y_max = max(y_coords)

            margin_x = int((x_max - x_min) * w * 0.1)
            margin_y = int((y_max - y_min) * h * 0.1)

            x1 = max(0, int(x_min * w) - margin_x)
            y1 = max(0, int(y_min * h) - margin_y)
            x2 = min(w, int(x_max * w) + margin_x)
            y2 = min(h, int(y_max * h) + margin_y)

            fake_contour = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32
            ).reshape(1, -1, 2)

            wrapped = ContourWrapper(fake_contour)
            
            handedness = self._get_handedness_label(result.handedness, idx)

            wrapped.hand_info = {
                "bbox": (x1, y1, x2, y2),
                "handedness": handedness,
                "landmarks": [
                    (lm.x, lm.y, lm.z) for lm in hand_landmarks
                ],
                "color": self._hand_colours[idx % len(self._hand_colours)],
            }

            wrapped_contours.append(wrapped)
            self._last_results.append({
                "landmarks": hand_landmarks,
                "handedness": handedness
            })

        self._last_contours = wrapped_contours
        return wrapped_contours

    def get_hand_bounding_box(self, frame, contours=None):
        """
        Return a list of bounding boxes (x1, y1, x2, y2) for all detected hands.

        Args:
            frame: Unused, kept for API compatibility.
            contours: If provided, reads bbox from each contour's hand_info.
                      If None, re-runs detection on the last frame.
        """
        if contours is None:
            contours = self._last_contours
        else:
            self._last_contours = contours

        boxes = []
        for c in contours:
            if hasattr(c, "hand_info"):
                boxes.append(c.hand_info["bbox"])
            elif isinstance(c, np.ndarray):
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, x + w, y + h))
            elif hasattr(c, "contour"):
                if hasattr(c, "hand_info"):
                    boxes.append(c.hand_info["bbox"])
                else:
                    x, y, w, h = cv2.boundingRect(c.contour)
                    boxes.append((x, y, x + w, y + h))

        return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    def extract_hand_region(self, frame, box):
        """Crop the hand region defined by box from frame."""
        x1, y1, x2, y2 = box
        return frame[y1:y2, x1:x2]

    def draw_landmarks(self, frame, contours=None):
        """
        Draw hand landmarks and connections on the frame.

        Args:
            frame: BGR image (modified in place).
            contours: If provided, draws for those contours; otherwise reuses
                      last detection results.

        Returns:
            The annotated frame.
        """
        if contours is None:
            contours = self._last_contours
        else:
            self._last_contours = contours

        for idx, result in enumerate(self._last_results):
            hand_landmarks = result["landmarks"]
            colour = self._hand_colours[idx % len(self._hand_colours)]
            h, w = frame.shape[:2]

            for lm in hand_landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                cv2.circle(frame, (x, y), 5, colour, -1)

            for connection in self._connections:
                start_idx, end_idx = connection
                start_x = int(hand_landmarks[start_idx].x * w)
                start_y = int(hand_landmarks[start_idx].y * h)
                end_x = int(hand_landmarks[end_idx].x * w)
                end_y = int(hand_landmarks[end_idx].y * h)
                cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 0, 255), 2)

            if idx < len(contours):
                c = contours[idx]
                if hasattr(c, "hand_info"):
                    x1, y1, x2, y2 = c.hand_info["bbox"]
                    handedness = c.hand_info["handedness"]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                    cv2.putText(
                        frame,
                        handedness,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        colour,
                        2,
                    )

        return frame

    def draw_bounding_box(self, frame, box, label=None, color=(0, 255, 0)):
        """Draw a rectangle and optional label on the frame."""
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if label:
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
            )
        return frame

    def close(self):
        """Release the MediaPipe Hands resource."""
        self.detector.close()
        self._last_results = []
        self._last_contours = []