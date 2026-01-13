import os

import cv2
import numpy as np

class ComputationalRephotographer:
    def __init__(self):
        # Initialize SIFT detector
        self.sift = cv2.SIFT_create()

        # FLANN parameters for matching
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    def load_image(self, path):
        """Loads an image in grayscale and checks for errors."""
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load image at {path}")
        return img

    def compute_pose(self, ref_image_path, current_image_path, output_path=None):
        """
        Main pipeline to estimate relative pose between a historical reference
        and a current image.
        """
        try:
            img1 = self.load_image(ref_image_path)
            img2 = self.load_image(current_image_path)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return

        # 1. Feature Detection
        kp1, des1 = self.sift.detectAndCompute(img1, None)
        kp2, des2 = self.sift.detectAndCompute(img2, None)

        if des1 is None or des2 is None or len(kp1) < 5 or len(kp2) < 5:
            print("Error: Not enough features detected.")
            return

        # 2. Feature Matching & Adaptive Ratio Test
        matches = self.flann.knnMatch(des1, des2, k=2)

        # The paper suggests a strict 0.6 ratio, but real-world historical
        thresholds = [0.6, 0.75, 0.85]
        good_matches = []
        pts1 = []
        pts2 = []

        print(f"--- Processing: {os.path.basename(ref_image_path)} vs {os.path.basename(current_image_path)} ---")

        for ratio in thresholds:
            temp_matches = []
            temp_pts1 = []
            temp_pts2 = []

            for m, n in matches:
                if m.distance < ratio * n.distance:
                    temp_matches.append(m)
                    temp_pts1.append(kp1[m.queryIdx].pt)
                    temp_pts2.append(kp2[m.trainIdx].pt)

            # We need at least 8 points for stable Essential Matrix estimation
            if len(temp_matches) >= 8:
                good_matches = temp_matches
                pts1 = np.array(temp_pts1)
                pts2 = np.array(temp_pts2)
                print(f"Success: Found {len(good_matches)} matches using ratio threshold {ratio}")
                break

        if len(good_matches) < 8:
            print("FAILED: Could not find enough reliable matches.")
            return

        # 3. Geometric Verification (Essential Matrix)
        focal_length = img1.shape[1]  # Approximation if uncalibrated
        principal_point = (img1.shape[1] / 2, img1.shape[0] / 2)

        E, mask = cv2.findEssentialMat(
            pts1, pts2,
            focal=focal_length,
            pp=principal_point,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )

        if E is None:
            print("Error: Geometric verification failed.")
            return

        inliers_count = np.sum(mask)

        # 4. Recover Pose
        _, R, t, _ = cv2.recoverPose(E, pts1, pts2, focal=focal_length, pp=principal_point)

        # 5. Output Metrics
        self._print_metrics(inliers_count, R, t)

        # 6. Visualization
        self._visualize(img1, kp1, img2, kp2, good_matches, mask, output_path)

    def _print_metrics(self, inliers, R, t):
        rotation_vector, _ = cv2.Rodrigues(R)
        rotation_magnitude = np.linalg.norm(rotation_vector) * (180 / np.pi)

        print(f"\n--- Analysis Results ---")
        print(f"Geometric Inliers: {inliers} (Valid 3D Points)")

        # Heuristic confidence levels
        if inliers > 20 and rotation_magnitude < 45:
            print(f"Confidence: HIGH (Likely the same scene)")
        elif inliers > 8:
            print(f"Confidence: MODERATE (Check visual alignment)")
        else:
            print(f"Confidence: LOW (Geometry is weak)")

        print(f"Rotation Error: {rotation_magnitude:.2f} degrees")
        print(f"Translation Vector: [{t[0][0]:.2f}, {t[1][0]:.2f}, {t[2][0]:.2f}]")

    def _visualize(self, img1, kp1, img2, kp2, matches, mask, output_path):
        draw_params = dict(
            matchColor=(0, 255, 0),
            singlePointColor=None,
            matchesMask=mask.ravel().tolist(),
            flags=2
        )
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, **draw_params)

        # Resize for display if too large
        scale = 1000 / img_matches.shape[1]
        if scale < 1:
            img_matches = cv2.resize(img_matches, (0, 0), fx=scale, fy=scale)

        if output_path:
            cv2.imwrite(output_path, img_matches)
            print(f"\nVisualization saved to {output_path}")
        else:
            cv2.imshow("Robust Matches", img_matches)
            print("\n[INFO] Displaying results window. Press ANY KEY on the window to exit...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()