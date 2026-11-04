# object-size-measurement
Measure real-world object dimensions in images using OpenCV and a reference object of known size.  If you want a slightly more casual version:  Python + OpenCV tool that measures objects in a photo in centimeters, using a coin or card as a size reference.

This project measures the real size of objects in a photo. It segments each object with thresholding and morphology, finds its contour, fits a rotated bounding box, and converts pixels to centimeters using a reference object of known size placed in the same image.

Built for the Image and Audio Processing course.
