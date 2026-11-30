"""Display the 50 strongest SIFT keypoints in Variant 9."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from project_data import DATA_DIR, ensure_data


def main():
    image_path = DATA_DIR / "Simulation" / "Variants9.tif"
    ensure_data(image_path)
    raw = tifffile.imread(image_path)

    # Convert the 16-bit capture to an 8-bit working copy for OpenCV.
    low, high = np.percentile(raw, [1, 99.5])
    if high <= low:
        raise ValueError("The selected intensity range has no contrast.")
    scaled = (raw.astype(np.float32) - low) * (255 / (high - low))
    image = np.clip(scaled, 0, 255).astype(np.uint8)

    sift = cv2.SIFT_create(nfeatures=2500)
    keypoints, descriptors = sift.detectAndCompute(image, None)
    print(f"{image_path.name}: {len(keypoints)} keypoints")
    if descriptors is not None:
        print(f"Descriptor array shape: {descriptors.shape}")

    # Each circle shows the feature size. Its short line shows the orientation.
    strongest = sorted(keypoints, key=lambda point: point.response, reverse=True)[:50]
    preview = cv2.drawKeypoints(
        image, strongest, None, color=(0, 0, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    plt.title(f"{image_path.name} — {len(strongest)} strongest SIFT keypoints")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
