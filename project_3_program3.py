import cv2
import numpy as np


def run_program_3():
    query_img = cv2.imread('photo_3_query.jpg')
    cap = cv2.VideoCapture('video_3_train.mp4')

    if query_img is None or not cap.isOpened():
        print("Error: Could not load query image or video.")
        return

    query_gray = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(query_gray, None)

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    last_good_corners = None
    reference_area = None  # Back to learning the area dynamically
    MIN_MATCH_COUNT = 5

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp2, des2 = sift.detectAndCompute(frame_gray, None)

        good_matches = []
        if des2 is not None and len(des2) > 0:
            matches = flann.knnMatch(des1, des2, k=2)
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        outline_drawn = False
        matchesMask = None

        if len(good_matches) > MIN_MATCH_COUNT:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

            if M is not None:
                h, w = query_gray.shape
                pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(pts, M)

                if cv2.isContourConvex(np.int32(dst)):
                    current_area = cv2.contourArea(np.int32(dst))
                    is_valid_area = True

                    if reference_area is None:
                        if len(good_matches) >= 12:
                            reference_area = current_area
                        else:
                            is_valid_area = False
                    else:
                        if not (0.9 * reference_area <= current_area <= 1.1 * reference_area):
                            is_valid_area = False

                    if is_valid_area:
                        matchesMask = mask.ravel().tolist()
                        last_good_corners = dst
                        frame = cv2.polylines(frame, [np.int32(dst)], True, (0, 255, 0), 3, cv2.LINE_AA)
                        outline_drawn = True

        if not outline_drawn and last_good_corners is not None:
            frame = cv2.polylines(frame, [np.int32(last_good_corners)], True, (0, 0, 255), 3, cv2.LINE_AA)
            matchesMask = [0] * len(good_matches)

        draw_params = dict(matchColor=(0, 255, 0),
                           singlePointColor=None,
                           matchesMask=matchesMask,
                           flags=2)

        display_frame = cv2.drawMatches(query_img, kp1, frame, kp2, good_matches, None, **draw_params)

        cv2.imshow('Program 3: Video Tracking', display_frame)

        if cv2.waitKey(20) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_program_3()