import cv2
import numpy as np


def run_program_1():
    img = cv2.imread('photo_1.jpg')

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Harris Corner Detection
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=4, qualityLevel=0.01, minDistance=100, useHarrisDetector=True)
    img_harris = img.copy()

    if corners is not None:
        corners = np.intp(corners)
        for i in corners:
            x, y = i.ravel()
            # Indicate corners with clear circles
            cv2.circle(img_harris, (x, y), 8, (0, 0, 255), 2)
            cv2.circle(img_harris, (x, y), 2, (0, 0, 255), -1)

    # 2. SIFT Method
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(gray, None)
    img_sift = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    combined_img = np.hstack((img, img_harris, img_sift))

    height, width = combined_img.shape[:2]

    scale_factor = 0.7
    combined_img_resized = cv2.resize(combined_img, (int(width * scale_factor), int(height * scale_factor)))

    cv2.imshow('Program 1: Original | Harris | SIFT', combined_img_resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_program_1()