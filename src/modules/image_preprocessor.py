"""
ImagePreprocessor module for trajectory-to-image conversion.
Converts fingertip trajectories to normalized images suitable for CNN classification.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Sequence
import math

# Optional imports for advanced features
try:
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from skimage import morphology, filters
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


class ImagePreprocessor:
    """
    Converts trajectory data to preprocessed images for CNN classification.
    
    This class handles trajectory-to-image conversion, normalization,
    and resizing for consistent CNN input format.
    """
    
    def __init__(self, 
                 target_size: Tuple[int, int] = (64, 64),
                 line_thickness: int = 3,
                 background_color: int = 0,
                 line_color: int = 255):
        """
        Initialize the ImagePreprocessor.
        
        Args:
            target_size: Target image dimensions (width, height)
            line_thickness: Thickness of trajectory lines in pixels
            background_color: Background color value (0-255)
            line_color: Line color value (0-255)
        """
        self.target_size = target_size
        self.line_thickness = line_thickness
        self.background_color = background_color
        self.line_color = line_color
        
        # Padding for trajectory bounds
        self.padding = 14

    def _normalize_strokes(
        self,
        strokes: Sequence[Sequence[Tuple[int, int]]]
    ) -> Tuple[List[List[Tuple[int, int]]], Optional[Tuple[int, int, int, int]]]:
        """
        Normalize multiple strokes into a shared local coordinate system.

        Args:
            strokes: Collection of stroke point sequences

        Returns:
            Tuple of normalized strokes and original bounds
        """
        valid_strokes = [list(stroke) for stroke in strokes if stroke and len(stroke) >= 2]
        if not valid_strokes:
            return [], None

        x_coords = [point[0] for stroke in valid_strokes for point in stroke]
        y_coords = [point[1] for stroke in valid_strokes for point in stroke]

        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)

        min_x -= self.padding
        max_x += self.padding
        min_y -= self.padding
        max_y += self.padding

        width = max(max_x - min_x, 20)
        height = max(max_y - min_y, 20)

        if width == 20:
            center_x = (min_x + max_x) // 2
            min_x = center_x - 10
            max_x = center_x + 10

        if height == 20:
            center_y = (min_y + max_y) // 2
            min_y = center_y - 10
            max_y = center_y + 10

        normalized_strokes = []
        for stroke in valid_strokes:
            normalized_strokes.append([(point[0] - min_x, point[1] - min_y) for point in stroke])

        return normalized_strokes, (min_x, min_y, max_x, max_y)
    
    def trajectory_to_image(self, trajectory: List[Tuple[int, int]]) -> Optional[np.ndarray]:
        """
        Convert trajectory points to a 2D image with proper scaling.
        
        Args:
            trajectory: List of (x, y) coordinate tuples
            
        Returns:
            Grayscale image as numpy array, None if trajectory is empty
        """
        if not trajectory or len(trajectory) < 2:
            return None
        
        return self.strokes_to_image([trajectory])

    def strokes_to_image(
        self,
        strokes: Sequence[Sequence[Tuple[int, int]]]
    ) -> Optional[np.ndarray]:
        """
        Convert multiple pen strokes to a single image without connecting
        separate lift-and-restart segments.

        Args:
            strokes: Collection of stroke coordinate lists

        Returns:
            Grayscale image or None if there is not enough data
        """
        normalized_strokes, bounds = self._normalize_strokes(strokes)
        if not normalized_strokes or bounds is None:
            return None

        min_x, min_y, max_x, max_y = bounds
        width = max_x - min_x
        height = max_y - min_y

        # Adaptive line thickness: thicker lines for smaller drawings to ensure
        # the final 64x64 image has visible, well-formed strokes
        max_dim = max(width, height)
        if max_dim < 80:
            adaptive_thickness = max(self.line_thickness, 5)
        elif max_dim < 150:
            adaptive_thickness = max(self.line_thickness, 4)
        elif max_dim < 300:
            adaptive_thickness = max(self.line_thickness, int(max_dim * 0.02) + 2)
        else:
            adaptive_thickness = max(self.line_thickness, int(max_dim * 0.015) + 2)

        image = np.full((height, width), self.background_color, dtype=np.uint8)

        for stroke in normalized_strokes:
            for i in range(1, len(stroke)):
                pt1 = stroke[i - 1]
                pt2 = stroke[i]
                cv2.line(image, pt1, pt2, self.line_color, adaptive_thickness)

        return image
    
    def resize_image(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Resize image to target dimensions while maintaining aspect ratio.
        
        Args:
            image: Input image
            target_size: Target dimensions (width, height), uses default if None
            
        Returns:
            Resized image
        """
        if target_size is None:
            target_size = self.target_size
        
        target_width, target_height = target_size
        
        # Get current dimensions
        current_height, current_width = image.shape[:2]
        
        # Calculate aspect ratios
        current_aspect = current_width / current_height
        target_aspect = target_width / target_height
        
        # Determine scaling to fit within target size
        if current_aspect > target_aspect:
            # Image is wider, scale by width
            new_width = target_width
            new_height = int(target_width / current_aspect)
        else:
            # Image is taller, scale by height
            new_height = target_height
            new_width = int(target_height * current_aspect)
        
        # Resize image
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Create target-sized image with background color
        final_image = np.full((target_height, target_width), self.background_color, dtype=np.uint8)
        
        # Center the resized image
        y_offset = (target_height - new_height) // 2
        x_offset = (target_width - new_width) // 2
        
        final_image[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
        
        return final_image
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image pixel values for CNN input.
        
        Args:
            image: Input image
            
        Returns:
            Normalized image with values in range [0, 1]
        """
        # Convert to float and normalize to [0, 1]
        normalized = image.astype(np.float32) / 255.0
        
        return normalized
    
    def preprocess_trajectory(self, trajectory: List[Tuple[int, int]]) -> Optional[np.ndarray]:
        """
        Complete preprocessing pipeline: trajectory -> image -> resize -> normalize.
        
        Args:
            trajectory: List of (x, y) coordinate tuples
            
        Returns:
            Preprocessed image ready for CNN input, None if trajectory is invalid
        """
        # Convert trajectory to image
        image = self.trajectory_to_image(trajectory)
        
        if image is None:
            return None
        
        # Resize to target dimensions
        resized_image = self.resize_image(image)
        
        # Normalize pixel values
        normalized_image = self.normalize_image(resized_image)
        
        # Add channel dimension for CNN (Height, Width, 1)
        if normalized_image.ndim == 2:
            normalized_image = np.expand_dims(normalized_image, axis=-1)
            
        return normalized_image

    def preprocess_strokes(
        self,
        strokes: Sequence[Sequence[Tuple[int, int]]]
    ) -> Optional[np.ndarray]:
        """
        Complete preprocessing pipeline for multiple pen strokes.
        """
        image = self.strokes_to_image(strokes)
        if image is None:
            return None

        resized_image = self.resize_image(image)
        normalized_image = self.normalize_image(resized_image)

        if normalized_image.ndim == 2:
            normalized_image = np.expand_dims(normalized_image, axis=-1)

        return normalized_image
    
    def get_trajectory_bounds(self, trajectory: List[Tuple[int, int]]) -> Optional[Tuple[int, int, int, int]]:
        """
        Calculate bounding box of trajectory.
        
        Args:
            trajectory: List of (x, y) coordinate tuples
            
        Returns:
            Tuple of (min_x, min_y, max_x, max_y) or None if empty
        """
        if not trajectory:
            return None
        
        x_coords = [point[0] for point in trajectory]
        y_coords = [point[1] for point in trajectory]
        
        return (min(x_coords), min(y_coords), max(x_coords), max(y_coords))
    
    def calculate_image_dimensions(self, trajectory: List[Tuple[int, int]]) -> Tuple[int, int]:
        """
        Calculate optimal image dimensions for trajectory.
        
        Args:
            trajectory: List of (x, y) coordinate tuples
            
        Returns:
            Tuple of (width, height)
        """
        bounds = self.get_trajectory_bounds(trajectory)
        
        if bounds is None:
            return self.target_size
        
        min_x, min_y, max_x, max_y = bounds
        
        width = max_x - min_x + 2 * self.padding
        height = max_y - min_y + 2 * self.padding
        
        # Ensure minimum dimensions
        width = max(width, 20)
        height = max(height, 20)
        
        return (width, height)
    
    def set_drawing_style(self, 
                         line_thickness: Optional[int] = None,
                         background_color: Optional[int] = None,
                         line_color: Optional[int] = None) -> None:
        """
        Update drawing style parameters.
        
        Args:
            line_thickness: New line thickness
            background_color: New background color (0-255)
            line_color: New line color (0-255)
        """
        if line_thickness is not None:
            self.line_thickness = line_thickness
        if background_color is not None:
            self.background_color = background_color
        if line_color is not None:
            self.line_color = line_color
    
    def create_batch_images(self, trajectories: List[List[Tuple[int, int]]]) -> np.ndarray:
        """
        Process multiple trajectories into a batch of images.
        
        Args:
            trajectories: List of trajectory coordinate lists
            
        Returns:
            Batch of preprocessed images as numpy array
        """
        batch_images = []
        
        for trajectory in trajectories:
            processed_image = self.preprocess_trajectory(trajectory)
            
            if processed_image is not None:
                batch_images.append(processed_image)
        
        if not batch_images:
            return np.array([])
        
        # Stack images into batch format
        return np.array(batch_images)
    
    def validate_trajectory(self, trajectory: List[Tuple[int, int]]) -> bool:
        """
        Validate if trajectory is suitable for image conversion.
        
        Args:
            trajectory: List of (x, y) coordinate tuples
            
        Returns:
            True if trajectory is valid, False otherwise
        """
        if not trajectory or len(trajectory) < 2:
            return False
        
        # Check for reasonable coordinate values
        for x, y in trajectory:
            if not (0 <= x <= 10000 and 0 <= y <= 10000):
                return False
        
        # Check trajectory has some movement
        bounds = self.get_trajectory_bounds(trajectory)
        if bounds is None:
            return False
        
        min_x, min_y, max_x, max_y = bounds
        width = max_x - min_x
        height = max_y - min_y
        
        # Trajectory should have minimum movement
        return width >= 5 or height >= 5
    
    def apply_gaussian_smoothing(self, image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """
        Apply Gaussian smoothing to reduce noise and refine strokes.
        
        Args:
            image: Input image
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Smoothed image
        """
        # Apply Gaussian blur
        smoothed = cv2.GaussianBlur(image, (0, 0), sigma)
        
        return smoothed
    
    def apply_morphological_operations(self, image: np.ndarray, operation: str = 'closing') -> np.ndarray:
        """
        Apply morphological operations to refine stroke quality.
        
        Args:
            image: Input binary/grayscale image
            operation: Type of operation ('closing', 'opening', 'dilation', 'erosion')
            
        Returns:
            Processed image
        """
        # Create morphological kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        if operation == 'closing':
            # Fill small gaps in strokes
            processed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'opening':
            # Remove small noise
            processed = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        elif operation == 'dilation':
            # Thicken strokes
            processed = cv2.dilate(image, kernel, iterations=1)
        elif operation == 'erosion':
            # Thin strokes
            processed = cv2.erode(image, kernel, iterations=1)
        else:
            processed = image
        
        return processed
    
    def enhance_contrast(self, image: np.ndarray, method: str = 'clahe') -> np.ndarray:
        """
        Enhance image contrast for better stroke visibility.
        
        Args:
            image: Input grayscale image
            method: Enhancement method ('clahe', 'histogram_eq', 'gamma')
            
        Returns:
            Contrast-enhanced image
        """
        if method == 'clahe':
            # Contrast Limited Adaptive Histogram Equalization
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image.astype(np.uint8))
        elif method == 'histogram_eq':
            # Global histogram equalization
            enhanced = cv2.equalizeHist(image.astype(np.uint8))
        elif method == 'gamma':
            # Gamma correction
            gamma = 1.2
            enhanced = np.power(image / 255.0, gamma) * 255.0
            enhanced = enhanced.astype(np.uint8)
        else:
            enhanced = image
        
        return enhanced
    
    def optimize_line_thickness(self, image: np.ndarray, target_thickness: int = 3) -> np.ndarray:
        """
        Optimize line thickness for consistent stroke width.
        
        Args:
            image: Input binary/grayscale image
            target_thickness: Desired line thickness in pixels
            
        Returns:
            Image with optimized line thickness
        """
        # Convert to binary if needed
        if image.dtype != np.uint8:
            binary_image = (image * 255).astype(np.uint8)
        else:
            binary_image = image.copy()
        
        # Threshold to create binary image
        _, binary = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to achieve target thickness
        kernel_size = max(1, target_thickness)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Dilate to achieve target thickness
        optimized = cv2.dilate(binary, kernel, iterations=1)
        
        return optimized
    
    def remove_noise(self, image: np.ndarray, method: str = 'median') -> np.ndarray:
        """
        Remove noise from the image while preserving stroke quality.
        
        Args:
            image: Input image
            method: Noise removal method ('median', 'bilateral', 'non_local_means')
            
        Returns:
            Denoised image
        """
        if method == 'median':
            # Median filtering - good for salt and pepper noise
            denoised = cv2.medianBlur(image.astype(np.uint8), 3)
        elif method == 'bilateral':
            # Bilateral filtering - preserves edges while smoothing
            denoised = cv2.bilateralFilter(image.astype(np.uint8), 9, 75, 75)
        elif method == 'non_local_means':
            # Non-local means denoising - advanced noise removal
            denoised = cv2.fastNlMeansDenoising(image.astype(np.uint8))
        else:
            denoised = image
        
        return denoised
    
    def apply_stroke_refinement(self, image: np.ndarray) -> np.ndarray:
        """
        Apply comprehensive stroke refinement pipeline.
        
        Args:
            image: Input image
            
        Returns:
            Refined image with improved stroke quality
        """
        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            working_image = (image * 255).astype(np.uint8)
        else:
            working_image = image.copy()
        
        # Step 1: Remove noise
        denoised = self.remove_noise(working_image, method='median')
        
        # Step 2: Apply morphological closing to fill gaps
        closed = self.apply_morphological_operations(denoised, operation='closing')
        
        # Step 3: Optimize line thickness
        optimized = self.optimize_line_thickness(closed, target_thickness=self.line_thickness)
        
        # Step 4: Apply light smoothing
        smoothed = self.apply_gaussian_smoothing(optimized, sigma=0.5)
        
        # Step 5: Enhance contrast
        enhanced = self.enhance_contrast(smoothed, method='clahe')
        
        return enhanced
    
    def preprocess_trajectory_enhanced(self, trajectory: List[Tuple[int, int]], 
                                    apply_enhancement: bool = True) -> Optional[np.ndarray]:
        """
        Complete preprocessing pipeline with optional enhancement.
        
        Args:
            trajectory: List of (x, y) coordinate tuples
            apply_enhancement: Whether to apply enhancement and noise reduction
            
        Returns:
            Preprocessed and optionally enhanced image ready for CNN input
        """
        # Convert trajectory to image
        image = self.trajectory_to_image(trajectory)
        
        if image is None:
            return None
        
        # Apply enhancement if requested
        if apply_enhancement:
            image = self.apply_stroke_refinement(image)
        
        # Resize to target dimensions
        resized_image = self.resize_image(image)
        
        # Normalize pixel values
        normalized_image = self.normalize_image(resized_image)
        
        return normalized_image
    
    def compare_enhancement_methods(self, image: np.ndarray) -> dict:
        """
        Compare different enhancement methods on the same image.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with different enhanced versions
        """
        results = {
            'original': image,
            'gaussian_smooth': self.apply_gaussian_smoothing(image, sigma=1.0),
            'morphological_close': self.apply_morphological_operations(image, 'closing'),
            'contrast_clahe': self.enhance_contrast(image, 'clahe'),
            'noise_removal': self.remove_noise(image, 'median'),
            'full_refinement': self.apply_stroke_refinement(image)
        }
        
        return results
    
    def get_enhancement_settings(self) -> dict:
        """
        Get current enhancement settings.
        
        Returns:
            Dictionary of current enhancement parameters
        """
        return {
            'target_size': self.target_size,
            'line_thickness': self.line_thickness,
            'background_color': self.background_color,
            'line_color': self.line_color,
            'padding': self.padding
        }
    
    def set_enhancement_parameters(self, 
                                 gaussian_sigma: float = 1.0,
                                 morphology_kernel_size: int = 3,
                                 contrast_method: str = 'clahe',
                                 noise_method: str = 'median') -> None:
        """
        Set parameters for enhancement operations.
        
        Args:
            gaussian_sigma: Sigma for Gaussian smoothing
            morphology_kernel_size: Kernel size for morphological operations
            contrast_method: Method for contrast enhancement
            noise_method: Method for noise removal
        """
        self.gaussian_sigma = gaussian_sigma
        self.morphology_kernel_size = morphology_kernel_size
        self.contrast_method = contrast_method
        self.noise_method = noise_method
