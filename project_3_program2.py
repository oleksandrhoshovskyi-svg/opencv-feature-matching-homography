import cv2
import numpy as np


def run_program_2():
    query_img = cv2.imread('photo_2_query.jpg')
    train_img = cv2.imread('photo_2_train.jpg')

    query_gray = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)
    train_gray = cv2.cvtColor(train_img, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(query_gray, None)
    kp2, des2 = sift.detectAndCompute(train_gray, None)

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    train_img_outlined = train_img.copy()
    matchesMask = None

    if len(good_matches) > 10:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if M is not None:
            matchesMask = mask.ravel().tolist()

            h, w = query_gray.shape
            pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
            dst = cv2.perspectiveTransform(pts, M)

            train_img_outlined = cv2.polylines(train_img_outlined, [np.int32(dst)], True, (255, 0, 0), 4, cv2.LINE_AA)

    draw_params = dict(matchColor=(0, 255, 0),
                       singlePointColor=None,
                       matchesMask=matchesMask,
                       flags=2)

    result_img = cv2.drawMatches(query_img, kp1, train_img_outlined, kp2, good_matches, None, **draw_params)

    height, width = result_img.shape[:2]
    result_img_resized = cv2.resize(result_img, (int(width * 0.6), int(height * 0.6)))

    cv2.imshow('Program 2: Feature Matching', result_img_resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_program_2()