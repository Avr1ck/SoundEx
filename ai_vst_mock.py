import cv2
import mediapipe as mp
import numpy as np
import pygame
import rtmidi
import threading

# ---------------- MIDI SETUP ----------------
midi_out = rtmidi.MidiOut()
target_name = "AI_VST_Mock"  # your loopMIDI port name
found = False
for i, name in enumerate(midi_out.get_ports()):
    if target_name in name:
        midi_out.open_port(i)
        found = True
        break
if not found:
    midi_out.open_virtual_port("AI_VST_Mock")

def send_cc(cc, value, channel=0):
    value = int(np.clip(value, 0, 127))
    midi_out.send_message([0xB0 | channel, cc, value])

# ---------------- MAPPING MODE ----------------
# Default mappings
available_controls = ["X", "Y"]
mapping = {}

def mapping_mode():
    pygame.init()
    screen = pygame.display.set_mode((400, 200))
    pygame.display.set_caption("Hand MIDI Mapping Mode")
    font = pygame.font.SysFont("Arial", 18)
    clock = pygame.time.Clock()

    input_active = None
    typing = ""
    done = False

    while not done:
        screen.fill((30, 30, 30))
        y = 30
        for ctrl in available_controls:
            color = (0, 200, 0) if input_active == ctrl else (255, 255, 255)
            text = f"{ctrl}: {mapping.get(ctrl, '')}"
            label = font.render(text, True, color)
            screen.blit(label, (50, y))
            y += 40

        instr = font.render("Click axis, type CC number, Enter to start", True, (200, 200, 0))
        screen.blit(instr, (20, 140))

        pygame.display.flip()
        clock.tick(30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if 30 < my < 70:
                    input_active = "X"
                elif 70 < my < 110:
                    input_active = "Y"
            elif event.type == pygame.KEYDOWN and input_active:
                if event.key == pygame.K_RETURN:
                    input_active = None
                elif event.key == pygame.K_BACKSPACE:
                    typing = typing[:-1]
                elif event.unicode.isdigit():
                    typing += event.unicode
                    mapping[input_active] = int(typing)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                done = True

    pygame.quit()

mapping_mode()  # run mapping first

# ---------------- HAND TRACKING ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.6)
cap = cv2.VideoCapture(0)
alpha = 0.25
smoothed_x, smoothed_y = 0.5, 0.5
latest_hand = {"x": 0.5, "y": 0.5, "active": False}
running = True

def hand_tracking_loop():
    global smoothed_x, smoothed_y
    while running:
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]
            avg_x, avg_y = np.mean(xs), np.mean(ys)

            smoothed_x = alpha * avg_x + (1 - alpha) * smoothed_x
            smoothed_y = alpha * avg_y + (1 - alpha) * smoothed_y

            latest_hand["x"] = smoothed_x
            latest_hand["y"] = smoothed_y
            latest_hand["active"] = True
        else:
            latest_hand["active"] = False

        # Debug video
        h, w = frame.shape[:2]
        if result.multi_hand_landmarks:
            for landmark in result.multi_hand_landmarks[0].landmark:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
        cv2.imshow("Hand Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

thread = threading.Thread(target=hand_tracking_loop, daemon=True)
thread.start()

# ---------------- PYGAME GUI ----------------
pygame.init()
screen = pygame.display.set_mode((500, 300))
pygame.display.set_caption("AI Hand Controller")
font = pygame.font.SysFont("Arial", 18)
clock = pygame.time.Clock()

def draw_slider(x, y, w, h, val, name):
    pygame.draw.rect(screen, (40, 40, 40), (x, y, w, h), border_radius=8)
    fill_h = int(h * (val / 127))
    pygame.draw.rect(screen, (0, 200, 120), (x, y + (h - fill_h), w, fill_h), border_radius=8)
    label = font.render(f"{name}: {val:3d}", True, (255, 255, 255))
    screen.blit(label, (x - 10, y - 25))

controls = ["X", "Y"]

while running:
    screen.fill((20, 20, 20))
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    if latest_hand["active"]:
        for i, axis in enumerate(controls):
            val = int((1 - latest_hand[axis.lower()]) * 127) if axis=="Y" else int(latest_hand[axis.lower()]*127)
            cc = mapping.get(axis)
            if cc is not None:
                send_cc(cc, val)

    # Draw sliders
    for i, axis in enumerate(controls):
        val = int((1 - latest_hand[axis.lower()]) * 127) if axis=="Y" else int(latest_hand[axis.lower()]*127)
        draw_slider(120 + i * 140, 60, 60, 180, val, f"{axis} → CC {mapping.get(axis, '?')}")

    status = "HAND DETECTED" if latest_hand["active"] else "NO HAND"
    color = (0, 255, 0) if latest_hand["active"] else (255, 0, 0)
    label = font.render(status, True, color)
    screen.blit(label, (190, 260))

    pygame.display.flip()
    clock.tick(30)

running = False
cap.release()
cv2.destroyAllWindows()
midi_out.close_port()
pygame.quit()
