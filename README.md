# Computational Re-Photography Algorithm

A Python implementation of **robust viewpoint estimation for re-photography**.
This tool compares a historical reference photograph with a modern digital image to estimate the **relative camera pose** (rotation and translation), helping users align present-day photos with historical viewpoints.

---

## 📜 Research Background

This project is inspired by the paper ***Computational Re-Photography*** and focuses specifically on the **robust camera pose estimation** stage of the pipeline.

Reproducing a historical viewpoint “by eye” is extremely difficult due to the complexity of **6-DOF camera motion** (3D position + orientation) and differences in focal length, appearance, weathering, and lighting. This implementation concentrates on the core computer vision problem:

* Detecting repeatable visual features
* Matching them across large temporal appearance gaps
* Recovering the geometric relationship between the two camera views

---

## ✨ Features

* **SIFT Feature Detection**
  Uses SIFT (Scale-Invariant Feature Transform) for keypoint detection and description. SIFT is robust to scale changes, rotation, and linear illumination differences, making it well-suited for historical imagery.

* **Adaptive Feature Matching**
  While the original paper recommends a strict Lowe’s ratio test (≈ 0.6) for reliable matching, this implementation introduces an **adaptive fallback threshold** (up to 0.85).
  This helps recover sufficient correspondences when dealing with severe appearance changes common in old photographs.

* **Geometric Verification with RANSAC**
  Applies the **5-point algorithm** via Essential Matrix estimation inside a RANSAC loop to:

  * Identify geometrically consistent matches
  * Reject outliers caused by incorrect feature correspondences

* **Camera Pose Recovery**
  Decomposes the Essential Matrix to recover:

  * Relative rotation between views
  * Relative translation direction required to align the camera positions

---

## 🚀 Installation & Setup (using `uv`)

This project uses [`uv`](https://github.com/astral-sh/uv) for fast and reproducible Python package management.

### 1. Clone and initialize the project

```bash
git clone https://github.com/kasundularaam/computational_rephotography.git
cd computational_rephotography
uv init
```

### 2. Install dependencies

```bash
uv add opencv-python numpy
```

> **Note:** SIFT is included in modern builds of `opencv-python`, so no extra contrib packages are required for the core pipeline.

---

## 💻 Usage

Run the script using `uv run` to ensure it executes inside the managed environment.

### Basic comparison

```bash
uv run rephotographer.py path/to/historical_ref.jpg path/to/current_view.jpg
```

### Save feature-matching visualization

```bash
uv run rephotographer.py old.jpg new.jpg --output comparison_result.png
```

This is useful for headless servers or batch processing.

---

## 📊 Output Explanation

The script reports several metrics derived from geometric analysis:

* **Geometric Inliers**
  Number of feature matches consistent with a valid 3D camera model. Higher values generally indicate a better alignment.

* **Rotation Error**
  The angular difference between the estimated camera orientations.

* **Translation Vector**
  The direction the camera must move (up to scale) to match the historical viewpoint.

---

## 📚 References

This implementation is derived from and inspired by the following work:

> **[1] Computational Re-Photography**
> Soonmin Bae, Aseem Agarwala, and Frédo Durand
> *ACM Transactions on Graphics*, Vol. 29, No. 3, Article 24, June 2010
> 📄 [Paper PDF](https://people.csail.mit.edu/soonmin/rephoto/rephoto.pdf)
> 🔗 DOI: 10.1145/1805964.1805968

Related algorithms and techniques:

* **Relative Pose Estimation:**
  Stewénius et al., “Recent developments on direct relative orientation,” 2007

* **Feature Detection:**
  David G. Lowe, “Distinctive Image Features from Scale-Invariant Keypoints,” 2004

* **Robust Estimation:**
  RANSAC / MSAC-style robust sampling for geometric verification

---

## ⚠️ Disclaimer

This is an **independent academic implementation** created for learning and experimentation.
It is **not affiliated with Adobe Systems, Inc. or MIT CSAIL**.