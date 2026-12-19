# COMP3419 Assignment 1a — Motion Estimation (Macroblock Matching)

SID: 530297628
This document shows the requirements and steps to run my project. 

## Requirements
I tested this implementation with:
- Python 3.10+
- OpenCV (cv2)
- NumPy

Install dependencies:
``` pip install opencv-python numpy ```

## Input / Output
- Input video: monkey.avi (provided by the assignment. This must be placed in the project root).
- Output video: Generated in the outputs/ folder as monkey_out.avi.
- Optional debug frames: If SAVE_DEBUG_FRAMES=True, processed PNGs will be written into outputs/. This takes more storage space, but I used it for debugging.

## How to Run
1. Place monkey.avi is in the same directory as the code.
2. Run the main script:
```python main.py```
3. The program will:
- Load all frames from monkey.avi.
- Compute block-based motion vectors using SSD matching.
- Filter noisy vectors (based on variance, blue-screen suppression, SSD thresholds).
- Overlay colored arrows (green/yellow/red by magnitude) on the original frames.
- Save the final annotated video to outputs/monkey_out.avi.

## Files
- main.py – main program (contains algorithm + runner).

- helper_function.py – helper module for arrow drawing (provided/modified).

- outputs/ – directory where results are saved.

- README.txt.

- SID530297628_Ass1a.mp4 – demo recording.

## Parameters (Tunable in code)
- k: Half block size (default 9 → 19×19 blocks).

- stride: Step between block centroids.

- search_radius: Window size for candidate search.

- VAR_THRESH: Minimum variance to keep a block.

- MIN_MAG: Minimum arrow length to visualize.

- HSV_BLUE_LOWER / HSV_BLUE_UPPER: Range for background masking.

- tmin_pct / tmax_pct: Percentiles for SSD filtering.


Modify these constants in the script to adjust behavior.

## Demo Video

A separate MP4 file (SID530297628_Ass1a.mp4) is included in the submission. It demonstrates:

1. Brief explanation of my implementation.

2. The resulting output video with arrows overlaid.

**AI declaration**: I used ChatGPT 5 to format my md file and to fix bugs in my code. All ideas and implementation is my original work. 