from collections import deque
import numpy as np
import time

# Buffers to smooth out the YOLO detections (prevents flickering)
l1_buffer = deque(maxlen=20)
l2_buffer = deque(maxlen=20)

class TrafficController:
    def __init__(self):
        # Initial state of the intersection
        self.current_state = "GREEN_L1" 
        self.last_switch_time = time.time()
        self.yellow_duration = 3  # Seconds for Yellow transition
        self.min_green_time = 5   # Minimum seconds to stay Green before switching

    def update_state(self, l1_count, l2_count):
        """
        The main 'Brain' function that decides the light colors.
        """
        # 1. Add current counts to buffers
        l1_buffer.append(l1_count)
        l2_buffer.append(l2_count)
        
        # 2. Calculate average density
        avg1 = np.mean(l1_buffer) if l1_buffer else 0
        avg2 = np.mean(l2_buffer) if l2_buffer else 0
        elapsed = time.time() - self.last_switch_time

        # 3. Density Classification for the UI metrics
        def get_mode(avg):
            if avg >= 10: return "HIGH"
            if avg >= 3:  return "MEDIUM"
            return "LOW"

        mode1 = get_mode(avg1)
        mode2 = get_mode(avg2)

        # 4. State Machine Logic (The Switcher)
        if self.current_state == "GREEN_L1":
            # Switch if Lane 2 is busier and Lane 1 has had enough time
            if avg2 > avg1 + 2 and elapsed > self.min_green_time:
                self.current_state = "YELLOW_L1"
                self.last_switch_time = time.time()
        
        elif self.current_state == "YELLOW_L1":
            if elapsed > self.yellow_duration:
                self.current_state = "GREEN_L2"
                self.last_switch_time = time.time()

        elif self.current_state == "GREEN_L2":
            if avg1 > avg2 + 2 and elapsed > self.min_green_time:
                self.current_state = "YELLOW_L2"
                self.last_switch_time = time.time()

        elif self.current_state == "YELLOW_L2":
            if elapsed > self.yellow_duration:
                self.current_state = "GREEN_L1"
                self.last_switch_time = time.time()

        # 5. Convert States to Colors for the Dashboard
        sig1 = "GREEN" if self.current_state == "GREEN_L1" else ("YELLOW" if self.current_state == "YELLOW_L1" else "RED")
        sig2 = "GREEN" if self.current_state == "GREEN_L2" else ("YELLOW" if self.current_state == "YELLOW_L2" else "RED")

        return mode1, mode2, sig1, sig2