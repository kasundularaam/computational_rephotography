import argparse

from rephoto import ComputationalRephotographer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Computational Re-Photography Pose Estimator")
    parser.add_argument("reference", help="Path to historical reference image")
    parser.add_argument("current", help="Path to current viewpoint image")
    parser.add_argument("--output", "-o", help="Path to save visualization (optional)", default=None)

    args = parser.parse_args()

    rephotographer = ComputationalRephotographer()
    rephotographer.compute_pose(args.reference, args.current, args.output)