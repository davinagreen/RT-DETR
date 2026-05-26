# Image Processing workflow for AgroPest-12 image dataset

## Overview of the dataset:

AgroPest-12 is a curated dataset containing images of 12 classes of crop insects and pests. Each image is annotated with bounding boxes in YOLO format, making the dataset directly usable for object detection tasks. It can also be applied to image classification, enabling dual use in agricultural AI research.

## Image details
- Size: 640 x 640
- Brightness: 116.41
- Contrast: 56.28

## Preprocessing Strategy

- Denoise (fastMeans)
    - Removes noise from the image
- CLAHE (Contrast Limited Adaptive histogram Equalisation)
    - Enhances local contrast, makes pests stand out from background
- Edge Sharpening
    - Using Local normalisation to detect edges, making the object stand out from the image, even the smaller ones
    - Enhanced details to detect smaller pests or groups of pests
    - Helps model to detect bounderies
- Homomophic filtering
    - Further enhances the contrast of the image
- Combining images
    - Combining the best features from both images

## For Model Evaluation - Adding Artifacts

After we have trained our model, we will now be trying to test the robustness of your model by adding back image artifacts such as noise, brightness and darkness, contrast and occlusion to test how well our model can handle these cases. the model should be retrained on the new dataset to further enhance its robustness.

## Usage

Note: Some models such as YOLO has preprocessing algorithms built-in to its model. You can try feeding in the original dataset into the model and see the result and compare it with the pre-processed images.

Please refrain from using the resizing and rotating methods since the training dataset contains the classification bounding box data of the image. transforming the image will mean the model will not be able to correctly determine the ground truth of the insect position.

- In main() function, modify the path to the folder of images you want to process, then run the code.
- Processing all the image will require ~2hrs just for the training set (based on the speed of M1 Macbook Air at ~0.5seconds/image)
