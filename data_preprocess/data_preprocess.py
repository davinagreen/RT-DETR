import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

# import the image
def import_image(image_path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return img

# Module 1: Denoising
def denoise_image(img):
    img_denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    return img_denoised

# Module 2: Contrast Enhancement using CLAHE
def enhance_contrast(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    img_enhanced = cv2.merge([l_enhanced, a, b])
    img_enhanced = cv2.cvtColor(img_enhanced, cv2.COLOR_LAB2BGR)
    return img_enhanced

# Module 3: Sharpening
def sharpen_image(img):
    kernel = np.array([[-1,-1,-1],
                      [-1, 9,-1],
                      [-1,-1,-1]])
    img_sharpened = cv2.filter2D(img, -1, kernel)
    return img_sharpened

# Additional Module: Local Normalization
def local_normalization(img, kernel_size=21):
    """
    Local contrast normalization
    Makes features more uniform across the image
    
    Use for: Images with very uneven lighting or contrast variations
    
    Args:
        img: Input image (BGR)
        kernel_size: Size of local region (must be odd)
    
    Returns:
        Locally normalized image
    """
    # Convert to float
    img_float = img.astype(np.float32)
    
    # Calculate local mean and std
    local_mean = cv2.blur(img_float, (kernel_size, kernel_size))
    local_sq_mean = cv2.blur(img_float**2, (kernel_size, kernel_size))
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0)) + 1e-5
    
    # Normalize
    normalized = (img_float - local_mean) / local_std
    
    # Scale back to [0, 255]
    normalized = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)
    normalized = normalized.astype(np.uint8)
    
    return normalized

# Additional Module: Homomorphic Filtering
def homomorphic_filter_color_lab(img, d0=30):
    """
    Apply homomorphic filtering to LAB's L channel, preserve color
    BEST METHOD - Separates brightness from color perfectly
    
    Args:
        img: Input BGR image
        d0: Cutoff frequency (20-50)
    
    Returns:
        Color image with normalized illumination
    """
    # Convert to LAB color space (separates lightness from color)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply homomorphic filter to L (lightness) channel only
    l_float = l.astype(np.float32)
    
    # Low frequency (illumination)
    low_freq = cv2.GaussianBlur(l_float, (0, 0), d0)
    
    # High frequency (details)
    high_freq = l_float - low_freq
    
    # Reconstruct: suppress illumination, boost details
    l_enhanced = low_freq * 0.5 + high_freq * 1.5 + l_float * 0.5
    
    # Normalize back to 0-255
    l_enhanced = cv2.normalize(l_enhanced, None, 0, 255, cv2.NORM_MINMAX)
    l_enhanced = l_enhanced.astype(np.uint8)
    
    # Merge back with original color channels
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    return result

# Module 4: Resize and apply padding (Optional, only use if needed)
def resize_with_padding(img, target_size=(640, 640)):
    h, w = img.shape[:2]
    scale = min(target_size[0] / w, target_size[1] / h)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    delta_w = target_size[0] - new_w
    delta_h = target_size[1] - new_h
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    
    color = [0, 0, 0]
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    print("Image resized and padded")
    return img_padded

# (Optional) edge detection algorithm
def refined_inverted_fusion(img, edge_brightness=255, background_suppress=0.5):
    """
    Refined version matching the reference image exactly:
    - Clean morphological base (darker, smooth)
    - Strong white edges on ant only
    - Minimal background noise
    
    Args:
        img: Input image (BGR)
        edge_brightness: Brightness of edge lines (200-255)
        background_suppress: How much to darken background (0.5-0.9)
    
    Returns:
        Grayscale image with clean white edges on dark base
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # STEP 1: Create clean morphological base
    # Use closing to smooth and fill small holes
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    morph_base = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel_large)
    
    # Smooth further with bilateral filter to reduce texture
    morph_base = cv2.bilateralFilter(morph_base, 9, 75, 75)
    
    # Darken the base to make edges stand out
    morph_base = (morph_base.astype(np.float32) * background_suppress).astype(np.uint8)
    
    # STEP 2: Extract ONLY strong, clean edges
    # Use multiple edge detection but threshold aggressively
    
    # Method A: Morphological gradient (structure edges)
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    morph_gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel_small)
    
    # Threshold morphological gradient to keep only strong edges
    _, strong_morph_edges = cv2.threshold(morph_gradient, 20, 255, cv2.THRESH_BINARY)
    
    # Method B: Canny edges on slightly blurred image (less noise)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    canny_edges = cv2.Canny(blurred, 40, 120)
    
    # Method C: Local normalization edges (captures fine details)
    gray_float = gray.astype(np.float32)
    kernel_size = 21
    local_mean = cv2.blur(gray_float, (kernel_size, kernel_size))
    local_sq_mean = cv2.blur(gray_float**2, (kernel_size, kernel_size))
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0)) + 1e-5
    local_norm = (gray_float - local_mean) / local_std
    local_norm = cv2.normalize(local_norm, None, 0, 255, 
                               cv2.NORM_MINMAX).astype(np.uint8)
    
    # Get gradient from local normalized
    sobelx = cv2.Sobel(local_norm, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(local_norm, cv2.CV_64F, 0, 1, ksize=3)
    local_gradient = np.sqrt(sobelx**2 + sobely**2)
    local_gradient = cv2.normalize(local_gradient, None, 0, 255, 
                                   cv2.NORM_MINMAX).astype(np.uint8)
    
    # Threshold local gradient aggressively (top 20% only)
    threshold_val = np.percentile(local_gradient[local_gradient > 0], 80)
    _, local_edges = cv2.threshold(local_gradient, threshold_val, 255, cv2.THRESH_BINARY)
    
    # STEP 3: Combine edges intelligently
    # Use morphological edges as base, add canny for sharpness, 
    # add local edges for fine details
    combined_edges = cv2.bitwise_or(strong_morph_edges, canny_edges)
    combined_edges = cv2.bitwise_or(combined_edges, local_edges)
    
    # STEP 4: Clean up edges - remove noise, keep structure
    # Remove small isolated pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_OPEN, kernel)
    
    # Connect nearby edges
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel)
    
    # Optional: Thin edges for cleaner look
    # Skeletonization would be ideal but let's use erosion followed by dilation
    kernel_thin = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_ERODE, kernel_thin, iterations=1)
    
    # STEP 5: Create final result - bright edges on dark base
    result = morph_base.copy().astype(np.float32)
    edge_mask = (combined_edges > 0).astype(np.float32)
    
    # Set edges to bright white
    result = result * (1 - edge_mask) + edge_brightness * edge_mask
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return result

# display comparison plot
def plot_comparison(original, processed, output_path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axs[0].set_title('Original Image')
    axs[0].axis('off')
    
    axs[1].imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    axs[1].set_title('Processed Image')
    axs[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()
    print(f"Comparison plot saved to {output_path}")

# Main preprocessing function
def preprocess_pest_image(image_path, output_path=None, target_size=(640, 640)):
    start_time = time.time()
    # 1. Import image
    print("Step 1: Importing image...")
    img_original = import_image(image_path)
    print(f"  ✓ Image imported: {image_path}")
    
    # 2. Denoise
    print("\nStep 2: Applying denoising...")
    img_denoised = denoise_image(img_original)
    
    # 3. Contrast Enhancement
    print("\nStep 3: Enhancing contrast...")
    img_enhanced = enhance_contrast(img_denoised)
    
    # 4. Sharpening
    print("\nStep 4: Sharpening image...")
    img_sharpened = sharpen_image(img_enhanced)

    # 5. homomorphic filtering
    print("\nStep 5: Applying homomorphic filtering for illumination normalization...")
    img_final = homomorphic_filter_color_lab(img_sharpened)

    # Resize not needed for now
    # 6. Save if output path provided
    if output_path:
        cv2.imwrite(str(output_path), img_final)
        print(f"\n✓ Preprocessed image saved to: {output_path}")
    
    # 7. Create visualization
    # print("\nStep 6: Creating visualization...")
    # fig_path = Path(output_path).with_name("preprocessing_comparison.png") if output_path else "preprocessing_comparison.png"
    # plot_comparison(img_original, img_final, fig_path)
    
    end_time = time.time()
    print(f"  Processing time: {end_time - start_time:.2f} seconds")
    return img_final

# batch processing function
def batch_preprocess(input_folder, output_folder, target_size=(640, 640), skip_visualization=True):
    """
    Process all images in a folder
    
    Args:
        input_folder: Path to folder containing images
        output_folder: Path to save processed images
        target_size: Target size for images (if resizing)
        skip_visualization: If True, don't create comparison plots for each image
    
    Returns:
        Number of successfully processed images
    """
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(ext))
        image_files.extend(input_path.glob(ext.upper()))
    
    if not image_files:
        print(f"No images found in {input_folder}")
        return 0
    
    print(f"Found {len(image_files)} images to process")
    print(f"Output folder: {output_folder}")
    print("="*60)
    
    success_count = 0
    failed_images = []
    
    for idx, img_path in enumerate(image_files, 1):
        try:
            start_time = time.time()
            
            # Import image
            img_original = import_image(img_path)
            
            # Apply preprocessing pipeline
            img_denoised = denoise_image(img_original)
            img_enhanced = enhance_contrast(img_denoised)
            img_sharpened = sharpen_image(img_enhanced)
            img_final = homomorphic_filter_color_lab(img_sharpened)
            
            # Save processed image
            output_file = output_path / img_path.name
            cv2.imwrite(str(output_file), img_final)
            
            # Optionally create visualization for first few images
            if not skip_visualization and idx <= 3:
                fig_path = output_path / f"comparison_{img_path.stem}.png"
                plot_comparison(img_original, img_final, fig_path)
            
            success_count += 1
            end_time = time.time()
            print(f"\n[{idx}/{len(image_files)}] Processing time: {end_time - start_time:.2f} seconds")

        except Exception as e:
            print(f"  ✗ Error processing {img_path.name}: {str(e)}")
            failed_images.append(img_path.name)
    
    # Summary
    print("\n" + "="*60)
    print(f"Processing complete!")
    print(f"  Success: {success_count}/{len(image_files)}")
    if failed_images:
        print(f"  Failed: {len(failed_images)}")
        print(f"  Failed files: {', '.join(failed_images)}")
    
    return success_count


def process_all_splits(base_folder="archive", output_base="archive_preprocessed"):
    """
    Process all train/test/valid splits
    
    Args:
        base_folder: Base folder containing train/test/valid subfolders
        output_base: Base output folder for processed images
    """
    base_path = Path(base_folder)
    output_base_path = Path(output_base)
    
    # Define the splits to process
    splits = ['train', 'test', 'valid']
    
    print("Starting batch preprocessing for all splits...")
    print(f"Input base folder: {base_folder}")
    print(f"Output base folder: {output_base}")
    print("="*60)
    
    total_processed = 0
    
    for split in splits:
        input_folder = base_path / split / 'images'
        output_folder = output_base_path / split / 'images'
        
        if not input_folder.exists():
            print(f"\n⚠ Skipping {split}: folder not found at {input_folder}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing {split.upper()} set")
        print(f"{'='*60}")
        
        count = batch_preprocess(input_folder, output_folder)
        total_processed += count
    
    print(f"\n{'='*60}")
    print(f"ALL PROCESSING COMPLETE!")
    print(f"Total images processed: {total_processed}")
    print(f"{'='*60}")


def main():
    
    # OPTION 1: Process a single folder
    batch_preprocess(
        input_folder=Path("~/autodl-tmp/train/images").expanduser(),
        output_folder=Path("~/autodl-tmp/output").expanduser()
    )
    
    # OPTION 2: Process a single image (original functionality)
    # input_image = "archive/train/images/ants-3-_jpg.rf.a21debc8765ca27bd611de8869bbc9d0.jpg"
    # output_image = "ant_preprocessed.jpg"
    # processed_img = preprocess_pest_image(
    #     input_image,
    #     output_path=output_image,
    #     target_size=(640, 640)
    # )


if __name__ == "__main__":
    main()