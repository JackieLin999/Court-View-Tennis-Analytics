import torch
import torch.nn as nn
import cv2
import numpy as np
import joblib
from ultralytics import YOLO
from collections import deque

# ==========================================
# 1. MODEL DEFINITIONS
# ==========================================

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_c)
        )

    def forward(self, x):
        return self.block(x)

class TrackNet(nn.Module):
    def __init__(self, in_channels=9):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv3 = ConvBlock(64, 128)
        self.conv4 = ConvBlock(128, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.conv5 = ConvBlock(128, 256)
        self.conv6 = ConvBlock(256, 256)
        self.conv7 = ConvBlock(256, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.conv8 = ConvBlock(256, 512)
        self.conv9 = ConvBlock(512, 512)
        self.conv10 = ConvBlock(512, 512)
        
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv11 = ConvBlock(512, 256)
        self.conv12 = ConvBlock(256, 256)
        
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv13 = ConvBlock(256, 256)
        self.conv14 = ConvBlock(256, 128)
        
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv15 = ConvBlock(128, 128)
        self.conv16 = ConvBlock(128, 64)
        self.conv17 = ConvBlock(64, 64)
        self.conv18 = ConvBlock(64, 256)
        
        self.output_layer = nn.Conv2d(256, 1, kernel_size=1)

    def forward(self, x):
        x = self.pool1(self.conv2(self.conv1(x)))
        x = self.pool2(self.conv4(self.conv3(x)))
        x = self.pool3(self.conv7(self.conv6(self.conv5(x))))
        x = self.conv10(self.conv9(self.conv8(x)))
        x = self.conv12(self.conv11(self.up1(x)))
        x = self.conv14(self.conv13(self.up2(x)))
        x = self.conv16(self.conv15(self.up3(x)))
        x = self.conv18(self.conv17(x))
        return self.output_layer(x)

class BounceNet(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=128, num_classes=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_n = h_n[-1]
        h_n = self.dropout(h_n)
        return self.fc(h_n)

# ==========================================
# 2. LOAD MODELS
# ==========================================
scaler = joblib.load("LSTM/scaler.pkl") 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# Load TrackNet
print("Loading TrackNet...")
ball_model = TrackNet(in_channels=9)
state = torch.load("TrackNet/tracknet_finetuned.pth", map_location=device) 
ball_model.load_state_dict(state, strict=False)
ball_model.to(device).eval()

# Load Bounce Net
print("Loading Bounce Net...")
bounce_model = BounceNet(input_dim=4).to(device)
bounce_model.load_state_dict(torch.load("LSTM/bounce_net_best.pth", map_location=device))
bounce_model.eval()

# Load YOLO
print("Loading Player Segmentation...")
player_model = YOLO("Segmentation/segment_player_yolo.pt").to(device) 

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def preprocess(frame):
    frame = cv2.resize(frame, (640, 360))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0
    return frame

def make_input(f1, f2, f3):
    f1 = preprocess(f1)
    f2 = preprocess(f2)
    f3 = preprocess(f3)
    x = np.concatenate([f1, f2, f3], axis=2)
    x = np.transpose(x, (2, 0, 1))
    x = torch.from_numpy(x).unsqueeze(0)
    return x

# ==========================================
# 4. MAIN LOOP
# ==========================================

cap = cv2.VideoCapture("Video/demo.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter("out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

prev2, prev1 = None, None
ball_trail = deque(maxlen=16) 

# Logic Variables
current_speed_kmh = 0 
PX_TO_METERS = 0.05 
WINDOW_SIZE = 11
ball_history = deque(maxlen=WINDOW_SIZE)
ball_bounces = []
bounce_cooldown = 0 

print("Processing video...")

while True:
    ret, frame_clean = cap.read()
    if not ret:
        break
    
    draw_frame = frame_clean.copy()
    bounce_cooldown += 1

    # -----------------------------
    # A. DRAW PLAYERS
    # -----------------------------
    results = player_model(frame_clean, verbose=False)[0]
    player_centers = []
    
    if results.masks is not None:
        all_masks = results.masks.data.cpu().numpy()
        conf_scores = results.boxes.conf.cpu().numpy()
        sorted_indices = np.argsort(conf_scores)[::-1]
        top_2_indices = sorted_indices[:2]
        final_masks = all_masks[top_2_indices]
        
        player_mask = np.zeros((height, width), dtype=np.uint8)
        
        for m in final_masks:
            m_resized = cv2.resize(m.astype(np.uint8), (width, height))
            player_mask |= m_resized
            
            M = cv2.moments(m_resized)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                player_centers.append((cX, cY))
        
        red_layer = draw_frame.copy()
        red_layer[player_mask > 0] = (0, 0, 255)
        draw_frame = cv2.addWeighted(red_layer, 0.4, draw_frame, 0.6, 0)
        
        for (cX, cY) in player_centers:
            cv2.circle(draw_frame, (cX, cY), 7, (255, 255, 255), -1)
            cv2.circle(draw_frame, (cX, cY), 5, (255, 0, 0), -1)

    # -----------------------------
    # B. TRACK BALL & UPDATE TRAIL
    # -----------------------------
    if prev2 is not None:
        x_in = make_input(prev2, prev1, frame_clean).to(device)
        
        with torch.no_grad():
            pred = ball_model(x_in)
            heatmap = torch.sigmoid(pred).squeeze().cpu().numpy()
        
        if np.max(heatmap) > 0.3:
            y_raw, x_raw = np.unravel_index(np.argmax(heatmap), heatmap.shape)
            
            # --- 1. Scale Coordinates (Your Fix) ---
            # Using your manual scaling because TrackNet was trained slightly differently
            final_x = int(x_raw * 1280 / 640)
            final_y = int(y_raw * 720 / 360)
            
            # --- 2. Calculate Velocity & Update History ---
            # We calculate velocity BEFORE adding current point to trail
            if len(ball_trail) > 0:
                last_x, last_y = ball_trail[-1]
                
                # FIXED: Velocity is (Current - Previous)
                vx = final_x - last_x
                vy = final_y - last_y
                
                # Speed Calculation
                dist_pix = np.sqrt((final_y - last_y)**2 + (final_x - last_x)**2)
                dist_meters = dist_pix * PX_TO_METERS
                speed_mps = dist_meters * fps
                raw_speed_kmh = speed_mps * 3.6
                current_speed_kmh = (0.9 * current_speed_kmh) + (0.1 * raw_speed_kmh)
            else:
                vx, vy = 0, 0

            # Add to visualization trail
            ball_trail.append((final_x, final_y))
            
            # Add to model history (Using scaled coords to match CSV physics)
            ball_history.append([final_x, final_y, vx, vy])

            # -----------------------------
            # BOUNCE DETECTION
            # -----------------------------
            # We need a full window (11 frames) to predict
            if len(ball_history) == WINDOW_SIZE and bounce_cooldown > 50:
                input_seq = np.array(ball_history) # (11, 4)
                input_flat = input_seq.reshape(-1, 4) 
                
                # Normalize
                input_scaled = scaler.transform(input_flat) 
                input_scaled = input_scaled.reshape(1, WINDOW_SIZE, 4)
                
                history_tensor = torch.tensor(input_scaled, dtype=torch.float32).to(device)
                
                with torch.no_grad():
                    logits = bounce_model(history_tensor)
                    probs = torch.softmax(logits, dim=1)
                    pred_class = torch.argmax(probs, dim=1).item()
                
                # Class 1 = Bounce
                if pred_class == 2:
                    # The bounce occurred at the MIDDLE of the window (Frame 6 of 11)
                    mid_index = WINDOW_SIZE // 2
                    
                    # Retrieve the coordinates from that past frame
                    bounce_x = int(ball_history[mid_index][0])
                    bounce_y = int(ball_history[mid_index][1])
                    
                    ball_bounces.append((bounce_x, bounce_y))
                    bounce_cooldown = 0

    # -----------------------------
    # C. DRAW BALL TRAIL
    # -----------------------------
    for i, point in enumerate(ball_trail):
        fade_factor = (i + 1) / len(ball_trail)
        radius = int(4 * fade_factor) + 2
        cv2.circle(draw_frame, point, radius, (0, 255, 0), -1)

    # Info Box
    cv2.rectangle(draw_frame, (width - 250, 30), (width - 20, 100), (0, 0, 0), -1)
    speed_text = f"{int(current_speed_kmh)} km/h"
    text_color = (0, 255, 255) if current_speed_kmh > 100 else (255, 255, 255)
    
    cv2.putText(draw_frame, "BALL SPEED", (width - 230, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(draw_frame, speed_text, (width - 230, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 3)

    # Draw Bounces
    for loc in ball_bounces:
        cv2.circle(draw_frame, loc, 6, (0, 255, 255), -1)
        cv2.circle(draw_frame, loc, 8, (0, 0, 0), 2)

    out.write(draw_frame)
    
    prev2 = prev1
    prev1 = frame_clean.copy()

cap.release()
out.release()
print("Done. Saved to out3.mp4")