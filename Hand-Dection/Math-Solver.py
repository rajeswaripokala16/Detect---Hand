import cv2
import cvzone
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import google.generativeai as genai
from PIL import Image

# --- Gemini setup ---
genai.configure(api_key="AIzaSyDAnT0k_SP8APh8cQYa-2VCTt3ioX1XTEg")
model = genai.GenerativeModel('gemini-1.5-flash')

# --- Camera & Hand Detector ---
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
detector = HandDetector(staticMode=False, maxHands=1, modelComplexity=1,
                        detectionCon=0.7, minTrackCon=0.5)

def getHandInfo(img):
    hands, img = detector.findHands(img, draw=True, flipType=True)
    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        fingers = detector.fingersUp(hand)
        return fingers, lmList
    return None

def draw(info, prev_pos, canvas, img_shape):
    fingers, lmList = info
    current_pos = None

    # Draw: only index up
    if fingers == [0, 1, 0, 0, 0]:
        current_pos = lmList[8][0:2]
        if prev_pos is None:
            prev_pos = current_pos
        cv2.line(canvas, prev_pos, current_pos, (255, 0, 255), 10)

    # Clear: only thumb up
    elif fingers == [1, 0, 0, 0, 0]:
        canvas = np.zeros(img_shape, dtype=np.uint8)

    return current_pos, canvas

def sendToAI(model, canvas, fingers, last_sent):
    # Trigger when last three fingers up: [0,0,1,1,1]
    if fingers == [0, 0, 1, 1, 1] and not last_sent:
        pil_image = Image.fromarray(canvas)
        try:
            response = model.generate_content(["Solve this math problem:", pil_image])
            return response.text, True
        except Exception as e:
            return f"Error: {e}", True
    return None, last_sent

prev_pos = None
canvas = None
solution_text = ""
ai_sent_once = False  # debounce so it doesn’t call AI every frame

while True:
    success, img = cap.read()
    if not success:
        break
    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    info = getHandInfo(img)
    if info:
        fingers, lmList = info
        prev_pos, canvas = draw(info, prev_pos, canvas, img.shape)
        result, ai_sent_once = sendToAI(model, canvas, fingers, ai_sent_once)
        if result:
            solution_text = result
        # Reset debounce when hand relaxed (no special gesture)
        if fingers not in ([0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 1, 1, 1]):
            ai_sent_once = False
    else:
        prev_pos = None

    image_combined = cv2.addWeighted(img, 0.7, canvas, 0.3, 0)

    # Show AI result on screen
    if solution_text:
        cv2.putText(image_combined, solution_text[:80], (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Math Solver", image_combined)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
