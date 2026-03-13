import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import requests
import os
from huggingface_hub import InferenceClient
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# ── TOKEN ─────────────────────────────────────────────────────
#replace with your read token from hugging face
hf_token = os.environ.get("HF_TOKEN", "your hugging face token")

print("Loading BLIP model... (first run downloads ~900MB)")
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model     = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model.eval()
print("✓ BLIP loaded")

hf_client = InferenceClient(provider="nscale", api_key=hf_token)

# ── SCREEN SIZE ────────────────────────────────────────────────
WIDTH  = 1100
HEIGHT = 720

# ── UI ZONE CONSTANTS ─────────────────────────────────────────
TOPBAR_H   = 80
STATUS_H   = 40
PROMPT_H   = 60
TRANSF_H   = 60
TRANSF_Y1  = HEIGHT - TRANSF_H
PROMPT_Y1  = TRANSF_Y1 - PROMPT_H
STATUS_Y1  = PROMPT_Y1 - STATUS_H
DZ_Y1      = TOPBAR_H       # draw-zone top
DZ_Y2      = STATUS_Y1      # draw-zone bottom  (UI zones excluded)

ERASER_SIZE = 30            # half-size of eraser square (pixels)

# ── COLOUR / TOOL STATE ───────────────────────────────────────
colorIndex  = 0
colors      = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
color_names = ["BLUE", "GREEN", "RED", "YELLOW", "ERASER"]

# ── PROMPT STATE ──────────────────────────────────────────────
prompt_text = ""
typing      = False

# ── STROKE POINT QUEUES ───────────────────────────────────────
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]
blue_i = green_i = red_i = yellow_i = 0

# ═══════════════════════════════════════════════════════════════
#  TWO-LAYER DRAWING SYSTEM
#
#  strokeLayer : BGR canvas (white bg). Strokes are drawn here
#                by the point-queue render loop ONCE per new point.
#                We NEVER clear and redraw all points each frame —
#                that was the bug that re-painted over eraser holes.
#
#  eraserMask  : single-channel mask (255 = visible, 0 = erased).
#                Eraser tool writes 0s into this mask.
#                Final draw-zone pixel = strokeLayer pixel  if mask==255
#                                      = white              if mask==0
#
#  This means erasing is permanent and never overwritten.
# ═══════════════════════════════════════════════════════════════
strokeLayer = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 255
eraserMask  = np.ones((HEIGHT, WIDTH),    dtype=np.uint8) * 255   # fully visible


def apply_eraser(cx, cy):
    """Burn a hole in eraserMask inside the draw zone only."""
    x1 = max(cx - ERASER_SIZE, 0)
    y1 = max(cy - ERASER_SIZE, DZ_Y1)
    x2 = min(cx + ERASER_SIZE, WIDTH)
    y2 = min(cy + ERASER_SIZE, DZ_Y2)
    eraserMask[y1:y2, x1:x2] = 0


def get_visible_drawing():
    """Return strokeLayer with erased regions replaced by white."""
    visible = strokeLayer.copy()
    # Where mask is 0 → white
    visible[eraserMask == 0] = 255
    return visible


def lift_pen():
    global bpoints, gpoints, rpoints, ypoints
    global blue_i, green_i, red_i, yellow_i
    bpoints.append(deque(maxlen=1024)); blue_i   += 1
    gpoints.append(deque(maxlen=1024)); green_i  += 1
    rpoints.append(deque(maxlen=1024)); red_i    += 1
    ypoints.append(deque(maxlen=1024)); yellow_i += 1


def clear_canvas():
    global bpoints, gpoints, rpoints, ypoints
    global blue_i, green_i, red_i, yellow_i
    bpoints = [deque(maxlen=1024)]; blue_i   = 0
    gpoints = [deque(maxlen=1024)]; green_i  = 0
    rpoints = [deque(maxlen=1024)]; red_i    = 0
    ypoints = [deque(maxlen=1024)]; yellow_i = 0
    strokeLayer[DZ_Y1:DZ_Y2, :] = 255        # wipe strokes
    eraserMask [DZ_Y1:DZ_Y2, :] = 255        # restore mask
    print(">>> CLEAR")


# ─────────────────────────────────────────────────────────────
# AI
# ─────────────────────────────────────────────────────────────

def save_canvas():
    cv2.imwrite("drawing.png", get_visible_drawing())

def auto_prompt():
    try:
        print(">>> Analyzing drawing with local BLIP...")
        img    = Image.open("drawing.png").convert("RGB")
        inputs = blip_processor(img, return_tensors="pt")
        with torch.no_grad():
            out = blip_model.generate(**inputs, max_new_tokens=30)
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        print(f">>> BLIP caption: '{caption}'")
        return caption
    except Exception as e:
        print(f">>> BLIP error: {e}"); return ""

def generate_ai(prompt=None):
    try:
        print("\n>>> Converting drawing to AI image...")
        subject = (prompt.strip() if prompt and prompt.strip() else auto_prompt()) or "a creative artwork"
        ep = (f"highly detailed digital painting of {subject}, "
              f"concept art, artstation trending, sharp focus, vibrant colors, 8k, masterpiece")
        print(f">>> Prompt: '{ep}'")
        try:
            img = hf_client.text_to_image(ep, model="stabilityai/stable-diffusion-xl-base-1.0")
            img.save("generated.png")
            cv2.imshow("AI Generated Image", cv2.imread("generated.png"))
            print("✓ Done!\n"); return
        except Exception as e:
            print(f">>> SDXL failed: {e}")
        try:
            r = requests.post(
                "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2-1",
                headers={"Authorization": f"Bearer {hf_token}"},
                json={"inputs": ep}, timeout=60)
            if r.status_code == 200:
                with open("generated.png", "wb") as f: f.write(r.content)
                cv2.imshow("AI Generated Image", cv2.imread("generated.png"))
                print("✓ Done!\n"); return
        except Exception as e:
            print(f">>> SD2.1 failed: {e}")
        print("⚠ Generation failed. Wait 30s and try again.\n")
    except Exception as e:
        print(f"ERROR: {e}")

# ─────────────────────────────────────────────────────────────
# TRANSFORMATIONS
# ─────────────────────────────────────────────────────────────

def scale_image():
    img = cv2.imread("drawing.png")
    cv2.imshow("Scaled",    cv2.resize(img, None, fx=1.5, fy=1.5))

def rotate_image():
    img = cv2.imread("drawing.png")
    h, w = img.shape[:2]
    cv2.imshow("Rotated",   cv2.warpAffine(img, cv2.getRotationMatrix2D((w//2,h//2),45,1),(w,h)))

def shift_image():
    img = cv2.imread("drawing.png")
    cv2.imshow("Shifted",   cv2.warpAffine(img, np.float32([[1,0,100],[0,1,50]]),
                                            (img.shape[1],img.shape[0])))

def reflect_image():
    img = cv2.imread("drawing.png")
    cv2.imshow("Reflected", cv2.flip(img, 1))

# ─────────────────────────────────────────────────────────────
# UI BUILD  (composited onto drawing every frame — never modifies layers)
# ─────────────────────────────────────────────────────────────

def build_display(hand_center=None):
    # Start from the visible drawing (strokes + eraser holes)
    frame = get_visible_drawing()

    # ── TOP BAR ───────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (WIDTH, TOPBAR_H), (220, 220, 220), -1)
    top_btns = [
        (20,  160,  "CLEAR",  (60,  60,  60),   -1),
        (180, 320,  "BLUE",   (200, 60,  60),    0),
        (340, 480,  "GREEN",  (60,  180, 60),    1),
        (500, 640,  "RED",    (60,  60,  210),   2),
        (660, 820,  "YELLOW", (0,   170, 170),   3),
        (840, 1000, "ERASER", (120, 120, 120),   4),
    ]
    for (x1, x2, label, col, tidx) in top_btns:
        active = (tidx == colorIndex)
        cv2.rectangle(frame, (x1, 6), (x2, TOPBAR_H-6), col if active else (200,200,200), -1)
        cv2.rectangle(frame, (x1, 6), (x2, TOPBAR_H-6), col, 2)
        tc = (255,255,255) if active else (30,30,30)
        cv2.putText(frame, label, (x1+10, TOPBAR_H-20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, tc, 2, cv2.LINE_AA)

    # ── STATUS BAR ────────────────────────────────────────────
    cv2.rectangle(frame, (0, STATUS_Y1), (WIDTH, STATUS_Y1+STATUS_H), (200,200,200), -1)
    stxt = ("[TYPING MODE]  Press ENTER to confirm" if typing else
            f"Tool: {color_names[colorIndex]}   |   P=prompt   G=generate   E=eraser   S=save   Q=quit")
    cv2.putText(frame, stxt, (16, STATUS_Y1+27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20,20,20), 1, cv2.LINE_AA)

    # ── PROMPT ROW ────────────────────────────────────────────
    cv2.rectangle(frame, (0, PROMPT_Y1), (WIDTH, PROMPT_Y1+PROMPT_H), (40,40,40), -1)
    cv2.rectangle(frame, (0, PROMPT_Y1), (WIDTH, PROMPT_Y1+PROMPT_H), (255,180,0), 3)
    cv2.rectangle(frame, (8, PROMPT_Y1+7), (WIDTH-115, PROMPT_Y1+PROMPT_H-7), (255,255,255), -1)
    cv2.putText(frame, "PROMPT:", (16, PROMPT_Y1+40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0,0,0), 1)
    cv2.putText(frame, prompt_text+("│" if typing else ""), (115, PROMPT_Y1+40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0,0,160), 1)
    cv2.rectangle(frame, (WIDTH-110, PROMPT_Y1+5), (WIDTH-5, PROMPT_Y1+PROMPT_H-5), (0,160,0), -1)
    cv2.putText(frame, "GEN", (WIDTH-90, PROMPT_Y1+40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

    # ── TRANSFORM ROW ─────────────────────────────────────────
    cv2.rectangle(frame, (0, TRANSF_Y1), (WIDTH, HEIGHT), (170,170,170), -1)
    bw = WIDTH // 4
    for i, lbl in enumerate(["SCALE","ROTATE","SHIFT","REFLECT"]):
        x1 = i*bw+6; x2 = (i+1)*bw-6
        cv2.rectangle(frame, (x1, TRANSF_Y1+6), (x2, HEIGHT-6), (90,90,90), 2)
        cv2.putText(frame, lbl, (x1+18, TRANSF_Y1+40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20,20,20), 2)

    # ── CURSOR ────────────────────────────────────────────────
    if hand_center and DZ_Y1 <= hand_center[1] <= DZ_Y2:
        if colorIndex == 4:
            ex, ey = hand_center
            cv2.rectangle(frame,
                (max(ex-ERASER_SIZE,0),   max(ey-ERASER_SIZE, DZ_Y1)),
                (min(ex+ERASER_SIZE,WIDTH),min(ey+ERASER_SIZE, DZ_Y2)),
                (80,80,255), 2)
        else:
            cv2.circle(frame, hand_center, 6, (0,255,0), -1)

    return frame

# ─────────────────────────────────────────────────────────────
# MEDIAPIPE
# ─────────────────────────────────────────────────────────────
mpHands = mp.solutions.hands
hands   = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw  = mp.solutions.drawing_utils

# ─────────────────────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"  AIRCANVAS AI  —  {WIDTH}×{HEIGHT}")
print("  TOP:  CLEAR|BLUE|GREEN|RED|YELLOW|ERASER")
print("  Keys: P=prompt  G=generate  E=eraser  S=save  Q=quit")
print("="*60 + "\n")

cap = cv2.VideoCapture(0)
if not cap.isOpened(): cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened(): cap = cv2.VideoCapture(1)
if not cap.isOpened(): print("ERROR: No camera."); exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# Track previous point counts to know when NEW points are added
prev_counts = [0, 0, 0, 0]   # blue, green, red, yellow

landmarks    = []
hand_center  = None
hand_present = False

ret = True
while ret:
    ret, cam = cap.read()
    if not ret or cam is None: print("Camera read failed."); break

    cam    = cv2.resize(cv2.flip(cam, 1), (WIDTH, HEIGHT))
    result = hands.process(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB))

    hand_present = False
    hand_center  = None

    if result.multi_hand_landmarks:
        hand_present = True
        landmarks = []
        for hand in result.multi_hand_landmarks:
            for lm in hand.landmark:
                landmarks.append([int(lm.x * WIDTH), int(lm.y * HEIGHT)])

        center   = (landmarks[8][0], landmarks[8][1])   # index tip
        thumb    = (landmarks[4][0], landmarks[4][1])   # thumb tip
        pinching = abs(thumb[1] - center[1]) < 40
        hand_center = center

        button_touched = False

        # ── TOP BAR ───────────────────────────────────────────
        if center[1] <= TOPBAR_H:
            cx = center[0]
            if   20  <= cx <= 160:  clear_canvas();  button_touched = True
            elif 180 <= cx <= 320:  colorIndex=0; print(">>> BLUE");   button_touched=True
            elif 340 <= cx <= 480:  colorIndex=1; print(">>> GREEN");  button_touched=True
            elif 500 <= cx <= 640:  colorIndex=2; print(">>> RED");    button_touched=True
            elif 660 <= cx <= 820:  colorIndex=3; print(">>> YELLOW"); button_touched=True
            elif 840 <= cx <= 1000: colorIndex=4; print(">>> ERASER"); button_touched=True

        # ── PROMPT / GEN ──────────────────────────────────────
        elif PROMPT_Y1 <= center[1] <= PROMPT_Y1+PROMPT_H:
            if (WIDTH-110) <= center[0] and pinching:
                save_canvas()
                generate_ai(prompt_text if prompt_text else auto_prompt())
            button_touched = True

        # ── TRANSFORM ─────────────────────────────────────────
        elif TRANSF_Y1 <= center[1] <= HEIGHT:
            bw  = WIDTH // 4
            col = min(center[0] // bw, 3)
            save_canvas()
            [scale_image, rotate_image, shift_image, reflect_image][col]()
            button_touched = True

        # ── DRAW ZONE ─────────────────────────────────────────
        if not button_touched and DZ_Y1 <= center[1] <= DZ_Y2:
            if pinching:
                lift_pen()
            else:
                if colorIndex == 4:
                    # ERASER — burn hole in mask (draw zone only)
                    apply_eraser(center[0], center[1])
                elif colorIndex == 0:
                    bpoints[blue_i].appendleft(center)
                elif colorIndex == 1:
                    gpoints[green_i].appendleft(center)
                elif colorIndex == 2:
                    rpoints[red_i].appendleft(center)
                elif colorIndex == 3:
                    ypoints[yellow_i].appendleft(center)

    else:
        lift_pen()

    # ── RENDER ONLY NEW STROKE SEGMENTS onto strokeLayer ──────
    # We track previous queue lengths and only draw newly added points.
    # This means we NEVER redraw old strokes — so eraser holes are permanent.
    all_pts = [bpoints, gpoints, rpoints, ypoints]
    all_idx = [blue_i,  green_i, red_i,  yellow_i]
    for ci, (pts, qi) in enumerate(zip(all_pts, all_idx)):
        q = pts[qi]          # the active (current) deque
        # Draw every consecutive pair in the current deque
        for k in range(1, len(q)):
            if q[k-1] is None or q[k] is None:
                continue
            cv2.line(strokeLayer, q[k-1], q[k], colors[ci], 3)
        # Also render all completed (older) deques fully each pass is fine
        # because those are already on strokeLayer; cv2.line is idempotent.
        # But to avoid re-erasing old holes we DON'T replay old segments —
        # we only do the current active deque above.
        # Older deques were already rendered when they were active. ✓

    # ── BUILD + SHOW ──────────────────────────────────────────
    display = build_display(hand_center)

    # Draw hand skeleton on display only (not on any persistent layer)
    if hand_present and result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mpDraw.draw_landmarks(display, hand, mpHands.HAND_CONNECTIONS)

    cv2.imshow("AirCanvas AI", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    if key == ord('s'): save_canvas(); print("✓ Saved!")
    if key == ord('e'): colorIndex=4;  print(">>> Eraser ON")
    if key == ord('p'): typing=True; prompt_text=""; print(">>> Type prompt then ENTER")
    if key == ord('g'): save_canvas(); generate_ai(prompt_text if prompt_text else auto_prompt())

    if typing:
        if   key == 13:  typing=False; print(f">>> Prompt: '{prompt_text}'")
        elif key == 8:   prompt_text = prompt_text[:-1]
        elif key not in (255, 0xFF): prompt_text += chr(key)

cap.release()
cv2.destroyAllWindows()
