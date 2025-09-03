import cv2
import mediapipe as mp
import numpy as np
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
WIDTH, HEIGHT = 1024, 768
FINGER_TIP_ID = 8

# Keyboard layout with shifted versions
keys = [
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "Back"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", ";"],
    ["Z", "X", "C", "V", "B", "N", "M", ",", ".", "/"],
    ["Shift", "Space", "Enter"]
]

shifted_keys = [
    ["!", "@", "#", "$", "%", "^", "&", "*", "(", ")", "Back"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", ":"],
    ["Z", "X", "C", "V", "B", "N", "M", "<", ">", "?"],
    ["Shift", "Space", "Enter"]
]

def draw_keys(img, key_set, caps_lock=False):
    key_coords = []
    x_start, y_start = 50, 150  # Start position adjusted down
    key_w, key_h = 70, 70  # Medium-sized keys
    offset = 10
    
    for row_idx, row in enumerate(key_set):
        # Center each row
        total_row_width = len(row) * key_w + (len(row) - 1) * offset
        x_start_row = (WIDTH - total_row_width) // 2
        
        for col_idx, key in enumerate(row):
            x = x_start_row + col_idx * (key_w + offset)
            y = y_start + row_idx * (key_h + offset)
            
            # Adjust width for special keys
            if key == "Space":
                w = key_w * 6
            elif key == "Back":
                w = key_w * 2
            elif key == "Shift":
                w = key_w * 1.5
                key_text = "CAPS" if caps_lock else "Shift"
            elif key == "Enter":
                w = key_w * 1.5
                key_text = key
            else:
                w = key_w
                key_text = key
                
            # Draw key
            color = (200, 200, 200)  # Default key color
            if key in ["Shift", "Back", "Enter"]:
                color = (180, 180, 255)  # Light blue for special keys
            elif key == "Space":
                color = (180, 255, 180)  # Light green for space
                
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + key_h)), color, -1)
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + key_h)), (100, 100, 100), 2)
            
            # Draw key text
            text_size = cv2.getTextSize(key_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = x + (w - text_size[0]) // 2
            text_y = y + (key_h + text_size[1]) // 2
            cv2.putText(img, key_text, (int(text_x), int(text_y)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            key_coords.append((key, x, y, w, key_h))
            
    return img, key_coords

# Initialize variables
hover_start_time = None
last_key_hovered = None
output_text = ""
trigger_delay = 1.0
caps_lock = False
shift_active = False
last_cursor_time = time.time()
cursor_visible = True
current_key_set = keys
last_backspace_time = 0
backspace_initial_delay = 0.5
backspace_repeat_delay = 0.1

cap = cv2.VideoCapture(0)
cap.set(3, WIDTH)
cap.set(4, HEIGHT)

while True:
    success, img = cap.read()
    if not success:
        break
        
    img = cv2.flip(img, 1)
    black_screen = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    
    # Draw keyboard
    screen, key_boxes = draw_keys(black_screen.copy(), current_key_set, caps_lock)
    current_time = time.time()
    
    # Blinking cursor logic
    if current_time - last_cursor_time > 0.5:
        cursor_visible = not cursor_visible
        last_cursor_time = current_time
    
    # Hand detection and key interaction
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = screen.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            if lm_list:
                x_tip, y_tip = lm_list[FINGER_TIP_ID][1], lm_list[FINGER_TIP_ID][2]
                cv2.circle(screen, (x_tip, y_tip), 12, (0, 255, 0), cv2.FILLED)
                
                hovered_key = None
                for key, x, y, w, h in key_boxes:
                    if x < x_tip < x + w and y < y_tip < y + h:
                        hovered_key = key
                        # Highlight hovered key
                        cv2.rectangle(screen, (int(x), int(y)), (int(x + w), int(y + h)), (0, 200, 255), -1)
                        cv2.putText(screen, key, (int(x + (w - 30) // 2), int(y + h // 2 + 15)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                        break

                if hovered_key:
                    if hovered_key == last_key_hovered:
                        time_hovered = current_time - hover_start_time
                        
                        # Special handling for Backspace
                        if hovered_key == "Back":
                            if time_hovered > backspace_initial_delay:
                                if current_time - last_backspace_time > backspace_repeat_delay:
                                    output_text = output_text[:-1]
                                    last_backspace_time = current_time
                        elif time_hovered > trigger_delay:
                            if hovered_key == "Space":
                                output_text += " "
                            elif hovered_key == "Shift":
                                caps_lock = not caps_lock
                                shift_active = not shift_active
                                current_key_set = shifted_keys if shift_active or caps_lock else keys
                            elif hovered_key == "Enter":
                                output_text += "\n"
                            elif hovered_key != "---":
                                if caps_lock or shift_active:
                                    output_text += hovered_key.upper() if len(hovered_key) == 1 else hovered_key
                                else:
                                    output_text += hovered_key.lower() if len(hovered_key) == 1 else hovered_key
                                if shift_active and not caps_lock:
                                    shift_active = False
                                    current_key_set = keys
                            hover_start_time = current_time  # Reset timer after action
                    else:
                        last_key_hovered = hovered_key
                        hover_start_time = current_time
                        last_backspace_time = 0
                else:
                    last_key_hovered = None
                    hover_start_time = None

    # Text display area with blinking cursor
    cv2.rectangle(screen, (50, 50), (WIDTH - 50, 120), (255, 255, 255), -1)
    cv2.rectangle(screen, (50, 50), (WIDTH - 50, 120), (0, 0, 0), 2)
    
    # Display the text with word wrapping
    text_x = 60
    text_y = 90
    max_width = WIDTH - 110  # Account for margins
    
    # Split text into lines if it contains newlines or would overflow
    lines = []
    current_line = ""
    for char in output_text:
        if char == '\n' or cv2.getTextSize(current_line + char, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0] > max_width:
            lines.append(current_line)
            current_line = "" if char == '\n' else char
        else:
            current_line += char
    if current_line:
        lines.append(current_line)
    
    # Display only the last few lines that fit in the display area
    max_lines = 2
    start_line = max(0, len(lines) - max_lines)
    for i, line in enumerate(lines[start_line:]):
        y_pos = text_y + i * 30
        cv2.putText(screen, line, (text_x, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    
    # Draw blinking cursor at end of text
    if cursor_visible:
        if lines:
            last_line = lines[-1]
            text_width = cv2.getTextSize(last_line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
            cursor_x = text_x + text_width + 2
            cursor_y = text_y + (len(lines) - 1 - start_line) * 30
            cv2.line(screen, (cursor_x, cursor_y - 20), (cursor_x, cursor_y + 5), (0, 0, 0), 2)

    # Display caps lock status
    caps_status = "CAPS LOCK: ON" if caps_lock else "CAPS LOCK: OFF"
    cv2.putText(screen, caps_status, (WIDTH - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                (0, 200, 0) if caps_lock else (0, 0, 200), 2)

    cv2.imshow("Enhanced Virtual Keyboard", screen)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()