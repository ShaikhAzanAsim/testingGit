import cv2
from fer import FER
import sys

# Initialize the FER detector
# This will download the pre-trained model weights the first time it's run.
try:
    emotion_detector = FER(mtcnn=True) # Using MTCNN for better face detection
except Exception as e:
    print(f"Error initializing FER model: {e}")
    print("Please ensure you have an active internet connection the first time you run this.")
    sys.exit()

# --- CHOOSE YOUR VIDEO SOURCE ---
# To use your webcam:
#video_source = 0 

# To use a video file, replace 0 with the file path:
video_source = r'C:\Users\QBS PC\QBS_CO\task4_emotionDetection\example_video.mp4' 

cap = cv2.VideoCapture(video_source)
# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30  # fallback to 30 if FPS=0

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # For .avi
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # For .mp4
out = cv2.VideoWriter('outputEmotionFer.avi', fourcc, fps, (frame_width, frame_height))
if not cap.isOpened():
    print(f"Error: Could not open video source '{video_source}'")
    sys.exit()

print("Starting video stream... Press 'q' to quit.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Finished processing video or failed to grab frame.")
        break

    # The detector returns a list of dictionaries, one for each face detected.
    # Each dictionary contains 'box' and 'emotions'.
    try:
        # result is a list of dictionaries
        results = emotion_detector.detect_emotions(frame)
    except Exception as e:
        # Sometimes, if no face is detected, the library might throw an error.
        # We can safely ignore it and continue to the next frame.
        results = []
        print(f"An error occurred during emotion detection: {e}")


    # Process each detected face
    for result in results:
        (x, y, w, h) = result["box"]
        emotions = result["emotions"]

        # Get the dominant emotion
        dominant_emotion = max(emotions, key=emotions.get)
        score = emotions[dominant_emotion]
        score = round(score, 2)
        print(f"Detected {dominant_emotion} with confidence {score}")
        # ---- THRESHOLD CHECK ----
        threshold = 0.45  # change this value (0.3 = 30% confidence)
        if score < threshold:
            print(f"Confidence {score} below threshold {threshold}, skipping annotation.")
            continue  # Skip this face if confidence is too low

        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Prepare the text to display (Emotion: Score%)
        text = f"{dominant_emotion}: {score:.2f}"

        # Put the text above the rectangle
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )
    # Write the frame (full size) to output file
    out.write(frame)
    # Resize frame before displaying
    h, w = frame.shape[:2]
    resized_frame = cv2.resize(frame, (w // 3, h // 3))

    # Display the resulting smaller frame
    cv2.imshow('Emotion Detector', resized_frame)


    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# When everything is done, release the capture and destroy windows
cap.release()
out.release()
cv2.destroyAllWindows()
print("Video stream closed and output saved as outputEmotionFer.avi")
