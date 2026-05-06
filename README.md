# OpenCV Feature Matching & Homography

Computer vision project using SIFT feature detection, FLANN-based matching, and homography estimation in OpenCV.

The project demonstrates how local image features can be detected, matched between images, and used to locate an object in another image or video frame.

## Features

- Harris corner detection
- SIFT keypoint detection and visualization
- Feature matching between two images
- FLANN-based matcher
- Lowe's ratio test for filtering matches
- Homography estimation with RANSAC
- Object outline projection using perspective transformation
- Video-based object tracking
- Fallback visualization using the last valid detected position

## Technologies Used

- Python
- OpenCV
- NumPy

## Project Structure

```text
opencv-feature-matching-homography/
├── project_3_program1.py
├── project_3_program2.py
├── project_3_program3.py
├── photo_1.jpg
├── photo_2_query.jpg
├── photo_2_train.jpg
├── photo_3_query.jpg
├── video_3_train.mp4
├── .gitignore
└── README.md
```

## Programs

### Program 1: Keypoint Detection

```bash
python project_3_program1.py
```

This program loads `photo_1.jpg` and compares:

- original image
- Harris corner detection result
- SIFT keypoint detection result

The results are displayed side by side.

### Program 2: Image Feature Matching

```bash
python project_3_program2.py
```

This program uses:

- `photo_2_query.jpg` as the query image
- `photo_2_train.jpg` as the train image

It detects SIFT features in both images, matches them using FLANN, filters matches with Lowe's ratio test, estimates a homography, and draws the detected object outline on the train image.

### Program 3: Video Object Tracking

```bash
python project_3_program3.py
```

This program uses:

- `photo_3_query.jpg` as the object to detect
- `video_3_train.mp4` as the video input

It tracks the query object in the video using SIFT feature matching and homography estimation.

If the object is temporarily not detected, the program can display the last valid detected position.

Press `q` to stop the video tracking program.

## How It Works

The main pipeline is:

```text
image/video frame
→ grayscale conversion
→ SIFT keypoint detection
→ descriptor matching with FLANN
→ ratio test filtering
→ homography estimation with RANSAC
→ perspective transformation
→ object outline drawing
```

## How to Run

Install dependencies:

```bash
pip install opencv-python numpy
```

Run one of the scripts:

```bash
python project_3_program1.py
python project_3_program2.py
python project_3_program3.py
```

## Notes

This project demonstrates classical feature-based object detection and tracking.

The tracking quality depends on image quality, object visibility, number of detected features, and stability of the homography estimation.
