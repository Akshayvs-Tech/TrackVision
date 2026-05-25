from ultralytics import YOLO
import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms

# ══════════════════════════════════════════════════════════════════
#  YOLOv8s-Pose  +  BoT-SORT  +  Deep ReID  (v6 – adaptive ReID)
# ══════════════════════════════════════════════════════════════════
#
#  Root causes found and fixed:
#
#  Bug 1 (CRITICAL): age_gallery() was never called during frames
#     with no detections → frames_absent was frozen → wrong person
#     appeared "just left" and won the match.
#     FIX: age_gallery() is now called EVERY frame unconditionally.
#
#  Bug 2: Strip-color features dragged similarity scores down to
#     0.46-0.54 range.  While discrimination improved (wider gap),
#     the absolute similarity was too low for any safe threshold.
#     FIX: Use CNN-only features.  MobileNetV3 produces 0.51-0.68
#     for correct matches depending on video type/angle.
#
#  Bug 3: BoT-SORT default track_buffer=30 forgets lost tracks
#     after ~1 second.
#     FIX: custom botsort_reid.yaml with track_buffer=900.
#
#  Bug 4: Fixed threshold (0.60) was too strict for portrait-mode
#     videos where re-entry scores drop to ~0.51 due to angle/scale
#     changes.  Pool update blended most-similar entry → converged
#     pool lost diversity, making cross-view matching harder.
#     FIX A: Adaptive threshold — relax to 75% of base when only
#       1 absent candidate exists (false-positive risk is near zero).
#     FIX B: Pool diversity — replace least-similar entry (not
#       most-similar) to keep gallery maximally diverse.
#     FIX C: Lower base threshold 0.60 → 0.55 for multi-person
#       scenes with varied camera angles.
# ══════════════════════════════════════════════════════════════════


# ── Tunable Parameters ────────────────────────────────────────────

REID_SIMILARITY_THRESHOLD = 0.55
# Base threshold.  Adaptive logic relaxes this further to 75% when
# there is only 1 absent gallery candidate (near-zero FP risk).
# Portrait-mode / cross-view correct matches score ~0.51-0.68.

GALLERY_MAX_FRAMES_ABSENT = 1800
# Real frames (correctly counted now). 1800 = 60s at 30fps.

EMBEDDING_ALPHA = 0.55
# EMA blend weight when updating gallery pool entries.

MAX_POOL_SIZE = 12
# Diverse embedding snapshots stored per person.

# ─────────────────────────────────────────────────────────────────


# ── Deep Feature Extractor (MobileNetV3-Small, CNN only) ──────────

print("Loading ReID backbone (MobileNetV3-Small)...")
_device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {_device.upper()}")

_backbone = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)
_backbone.classifier = torch.nn.Identity()
_backbone = _backbone.to(_device).eval()

_preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])
print("ReID backbone ready.\n")


# ─────────────────────────────────────────────────────────────────

def extract_embedding(frame: np.ndarray, box_xyxy: list):
    """
    Crop person and extract 576-d CNN embedding.
    Returns L2-normalised vector, or None if crop too small.
    """
    x1, y1, x2, y2 = map(int, box_xyxy)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1] - 1, x2)
    y2 = min(frame.shape[0] - 1, y2)

    if (x2 - x1) < 20 or (y2 - y1) < 40:
        return None

    crop     = frame[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    tensor = _preprocess(crop_rgb).unsqueeze(0).to(_device)

    with torch.no_grad():
        feat = _backbone(tensor)

    feat = feat.squeeze(0).cpu().numpy().astype(np.float32)

    norm = np.linalg.norm(feat)
    if norm == 0:
        return None
    return feat / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def best_pool_similarity(embedding: np.ndarray, pool: list) -> float:
    """
    Best cosine similarity between embedding and any pool entry.
    Using single best (not top-K average) because:
    - The best match in the pool is the closest pose/angle
    - Averaging dilutes with weaker matches from different poses
    - Best match gives the highest correct-match score → safer margin
    """
    if not pool:
        return -1.0
    return max(cosine_similarity(embedding, e) for e in pool)


# ─────────────────────────────────────────────────────────────────

class ReIDGallery:
    """
    Gallery of appearance embeddings for every known person.

    CRITICAL: age_gallery() must be called EVERY frame, even when
    there are no detections.  This was the root-cause bug.
    """

    def __init__(self, sim_threshold, max_absent, alpha, max_pool):
        self.sim_threshold = sim_threshold
        self.max_absent    = max_absent
        self.alpha         = alpha
        self.max_pool      = max_pool

        self.gallery         = {}
        self.id_map          = {}
        self._next_stable_id = 1

    # ─────────────────────────────────────────────────────────────
    def age_gallery(self):
        """
        ★ MUST be called EVERY frame, unconditionally. ★
        """
        for sid in list(self.gallery.keys()):
            self.gallery[sid]["frames_absent"] += 1

        for sid in list(self.gallery.keys()):
            if self.gallery[sid]["frames_absent"] > self.max_absent:
                stale = [bid for bid, s in self.id_map.items() if s == sid]
                for bid in stale:
                    del self.id_map[bid]
                del self.gallery[sid]
                print(f"  🗑  Stable ID {sid} forgotten "
                      f"(absent > {self.max_absent} frames)")

    # ─────────────────────────────────────────────────────────────
    def _update_pool(self, pool, new_emb):
        if len(pool) < self.max_pool:
            pool.append(new_emb)
            return

        # Replace the LEAST-similar entry (not most-similar).
        # Rationale: keeping the entry most unlike the new embedding
        # preserves maximum diversity across angles/scales/lighting.
        # The old approach (replace most-similar via EMA) caused the
        # pool to converge → weaker cross-view matching over time.
        sims = [cosine_similarity(new_emb, e) for e in pool]
        idx  = int(np.argmin(sims))
        pool[idx] = new_emb  # store directly — no blending needed

    # ─────────────────────────────────────────────────────────────
    def update(self, frame, botsort_ids, boxes_xyxy):
        """
        Called when detections exist.  age_gallery() must have been
        called already this frame.
        Returns list of Stable IDs (same order as botsort_ids).
        """

        embeddings = [extract_embedding(frame, box) for box in boxes_xyxy]

        # ════════════════════════════════════════════════════════
        # PASS 1 — Mark all KNOWN visible people as PRESENT
        # ════════════════════════════════════════════════════════
        for botsort_id, emb in zip(botsort_ids, embeddings):
            if botsort_id not in self.id_map:
                continue

            sid = self.id_map[botsort_id]
            if sid not in self.gallery:
                continue

            self.gallery[sid]["frames_absent"]   = 0
            self.gallery[sid]["last_tracker_id"] = botsort_id

            if emb is not None:
                self._update_pool(self.gallery[sid]["pool"], emb)

        # ════════════════════════════════════════════════════════
        # PASS 2 — Assign Stable IDs to NEW / RE-ENTERING IDs
        # ════════════════════════════════════════════════════════
        stable_ids = []

        for botsort_id, emb in zip(botsort_ids, embeddings):

            if botsort_id in self.id_map:
                stable_ids.append(self.id_map[botsort_id])
                continue

            # ── Score ALL absent gallery entries ──────────────
            candidates = []

            if emb is not None:
                for sid, entry in self.gallery.items():
                    if entry["frames_absent"] == 0:
                        continue

                    if not entry["pool"]:
                        continue

                    sim = best_pool_similarity(emb, entry["pool"])
                    candidates.append((sid, sim))

                    print(f"    [ReID] BoT-SORT {botsort_id} vs "
                          f"Stable ID {sid} "
                          f"(absent {entry['frames_absent']}f): "
                          f"sim = {sim:.4f}")

            candidates.sort(key=lambda x: x[1], reverse=True)

            # ── Decision: best match above adaptive threshold ─
            #
            #  Adaptive threshold logic:
            #    • 1 absent candidate  → relax to 75% of base
            #      (false-positive risk ≈ 0; no one to confuse with)
            #    • Multiple candidates → use full base threshold
            #      (stricter; need clear winner)
            #
            if len(candidates) == 1:
                effective_threshold = self.sim_threshold * 0.75
                thresh_note = f"adaptive={effective_threshold:.3f}"
            else:
                effective_threshold = self.sim_threshold
                thresh_note = f"base={effective_threshold:.3f}"

            assigned_sid = None

            if candidates and candidates[0][1] >= effective_threshold:
                assigned_sid = candidates[0][0]
                best_sim     = candidates[0][1]

                if len(candidates) >= 2:
                    gap = best_sim - candidates[1][1]
                    print(f"  ✅ RE-ID: BoT-SORT {botsort_id} → "
                          f"Stable ID {assigned_sid}  "
                          f"(sim={best_sim:.4f}, "
                          f"gap over 2nd={gap:.4f}, {thresh_note})")
                else:
                    print(f"  ✅ RE-ID: BoT-SORT {botsort_id} → "
                          f"Stable ID {assigned_sid}  "
                          f"(sim={best_sim:.4f}, {thresh_note})")

            if assigned_sid is not None:
                sid = assigned_sid
            else:
                sid = self._next_stable_id
                self._next_stable_id += 1
                if candidates:
                    print(f"  🆕 NEW: BoT-SORT {botsort_id} → "
                          f"Stable ID {sid}  "
                          f"(best_sim={candidates[0][1]:.4f} "
                          f"< threshold {self.sim_threshold})")
                else:
                    print(f"  🆕 NEW: BoT-SORT {botsort_id} → "
                          f"Stable ID {sid}  "
                          f"(no absent gallery entries)")

            self.id_map[botsort_id] = sid

            if sid not in self.gallery:
                self.gallery[sid] = {
                    "pool":            [],
                    "frames_absent":   0,
                    "last_tracker_id": botsort_id
                }

            self.gallery[sid]["frames_absent"]   = 0
            self.gallery[sid]["last_tracker_id"] = botsort_id
            if emb is not None:
                self._update_pool(self.gallery[sid]["pool"], emb)

            stable_ids.append(sid)

        return stable_ids


# ══════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

model = YOLO("yolov8s-pose.pt")

video_path = "aanand.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video. Check the filename/path.")
    exit()

fps    = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {width}x{height} @ {fps:.1f}fps | Total frames: {total}\n")

out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

reid = ReIDGallery(
    sim_threshold = REID_SIMILARITY_THRESHOLD,
    max_absent    = GALLERY_MAX_FRAMES_ABSENT,
    alpha         = EMBEDDING_ALPHA,
    max_pool      = MAX_POOL_SIZE
)

frame_num = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        conf    = 0.5,
        tracker = "botsort_reid.yaml",
        persist = True,
        verbose = False
    )

    annotated_frame = results[0].plot()

    # ★ CRITICAL: age gallery EVERY frame, even with no detections ★
    reid.age_gallery()

    if results[0].boxes.id is not None:

        botsort_ids = results[0].boxes.id.int().tolist()
        boxes_xyxy  = results[0].boxes.xyxy.tolist()
        keypoints   = results[0].keypoints.xy
        confidences = results[0].keypoints.conf

        stable_ids = reid.update(frame, botsort_ids, boxes_xyxy)

        for idx, (stable_id, box) in enumerate(zip(stable_ids, boxes_xyxy)):
            x1, y1, x2, y2 = map(int, box)

            label      = f"ID: {stable_id}"
            font       = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.75
            thickness  = 2

            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            lx = x1
            ly = max(y1 - 10, th + 4)

            cv2.rectangle(
                annotated_frame,
                (lx,      ly - th - baseline - 2),
                (lx + tw + 6, ly + baseline - 2),
                (30, 144, 255),
                cv2.FILLED
            )
            cv2.putText(
                annotated_frame,
                label,
                (lx + 3, ly - 2),
                font, font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

            if botsort_ids[idx] != stable_id:
                print(f"  Person Stable ID: {stable_id}  "
                      f"[BoT-SORT gave: {botsort_ids[idx]}]  ← RE-IDENTIFIED")

            person_kps = keypoints[idx]
            for kp_idx, (x, y) in enumerate(person_kps):
                if x > 0 and y > 0:
                    pass
                    # 0=Nose       1=Left Eye    2=Right Eye
                    # 3=Left Ear   4=Right Ear
                    # 5=L Shoulder 6=R Shoulder
                    # 7=L Elbow    8=R Elbow
                    # 9=L Wrist   10=R Wrist
                    # 11=L Hip    12=R Hip
                    # 13=L Knee   14=R Knee
                    # 15=L Ankle  16=R Ankle

    out.write(annotated_frame)

    frame_num += 1
    print(f"Processing frame {frame_num}/{total} "
          f"({(frame_num / total) * 100:.1f}%)", end="\r")

cap.release()
out.release()
print(f"\n✅ Done! Output saved to output.mp4")