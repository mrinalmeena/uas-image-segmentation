# UAS-DTU Round 2 — Software Task: Search & Rescue (Python - Numpy + OpenCV)
Task 2 - UAS DTU Assignment by Mrinal Meena (25/A04/019)

## What this program does

For each image in `input_images/`:
1. **Segments** ocean vs land and saves a colored overlay.
2. **Detects rescue pads** (3 circles: Blue, Pink, Grey) and **casualties** (Shapes: Star, Triangle, Square; Colors: Red=Severe, Yellow=Mild, Green=Safe).
3. Builds the **distance matrix** from each casualty to each pad.
4. **Assigns casualties to pads** with capacity limits (Blue=4, Pink=3, Grey=2) to **maximize a custom score** that combines priority and distance.

