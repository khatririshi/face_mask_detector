# test_webcam.py - Simple webcam test

import cv2
import time

print("=" * 50)
print("SIMPLE WEBCAM TEST")
print("=" * 50)

# Try to open webcam
print("\n📸 Opening webcam...")
cap = cv2.VideoCapture(0)

# Give camera time to initialize
time.sleep(2)

if not cap.isOpened():
    print("❌ ERROR: Could not open webcam!")
    print("\nPlease check:")
    print("1. Is your camera connected?")
    print("2. Is another app using the camera?")
    print("3. Do you have camera drivers installed?")
    exit()
else:
    print("✅ Webcam opened successfully!")

print("\n🎯 Testing webcam - Press any key to quit")
print("   A window should show your camera feed\n")

while True:
    # Read frame
    ret, frame = cap.read()
    
    if ret:
        # Add text to frame
        cv2.putText(frame, "Webcam Working!", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press any key to quit", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow("Webcam Test", frame)
        
        # Break if any key pressed
        if cv2.waitKey(1) != -1:
            break
    else:
        print("❌ Failed to read frame from webcam")
        break

# Clean up
cap.release()
cv2.destroyAllWindows()

print("\n✅ Test completed!")