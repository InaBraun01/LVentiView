import sys
import numpy as np
from scipy.ndimage.morphology import binary_dilation
from scipy.ndimage.measurements import center_of_mass
from scipy.stats import linregress
from skimage import measure
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import uniform_filter1d

from Python_Code.Utilis.pytorch_segmentation_utils import (
    produce_segmentation_at_required_resolution, simple_shape_correction
)
from Python_Code.Utilis.visualizeDICOM import planeToXYZ

def clean_slices_base(dicom_series, incomplete_frames, percentage = 0.7):
    """
    Remove z-slices that are above the valve plane based on valve plane detection.
    
    This function identifies and removes slices that are consistently above the valve plane
    across time frames. It uses a threshold-based approach where if a slice is above the
    valve plane in at least 30% of time frames, it's considered for removal.
    
    Args:
        dicom_series: DICOM series object containing:
            - slice_above_valveplane: 2D array (time_frames x z_stacks) indicating 
              which slices are above valve plane (0 = above, 1 = below)
            - prepped_seg: 4D segmentation array (time x z height x height x width)
            - prepped_data: 4D image data array (time x z height x height x width)
            - cleaned_data: 4D image data array (time x z height x height x width)
            - slices: number of z-slices
            - XYZs: list of spatial coordinates for each slice

        percentage: percentage of time-frames used as threshold (default 0.3 = 30%)
    Returns:
        list: Indices of z-slices that were removed
    
    Modifies:
        dicom_series.prepped_seg: Updated with slices removed
        dicom_series.prepped_data: Updated with slices removed  
        dicom_series.slices: Updated slice count
        dicom_series.XYZs: Updated coordinate list
    """

    number_time_frames = dicom_series.slice_above_valveplane.shape[0] - len(incomplete_frames)
    number_z_stacks = dicom_series.slice_above_valveplane.shape[1]
    
    # Use 70% of time frames as threshold for determining if slice should be removed
    threshold = int(percentage * number_time_frames)
    z_height_remove = []

    # Check each z-slice across all time frames
    for row in range(number_z_stacks):
        number_above_base = 0
        
        # Count how many time frames this slice is above the valve plane
        for col in range(number_time_frames):
            if dicom_series.slice_above_valveplane[col, row] == 1:  # 1 indicates above valve plane
                number_above_base += 1

            # If this slice is above valve plane in enough time frames, mark for removal
            if number_above_base >= threshold:
                z_height_remove.append(row)
                break

    
    # Handle edge case: add missing top layers if lower neighbors are already marked for removal
    # This ensures we don't leave isolated slices at the top 
    if (number_z_stacks - 3 in z_height_remove and 
        number_z_stacks - 2 not in z_height_remove and 
        number_z_stacks - 1 not in z_height_remove):
        if (number_z_stacks - 2) >= 0:
            z_height_remove.extend([number_z_stacks - 2])
        if (number_z_stacks - 1) >= 0:
            z_height_remove.extend([number_z_stacks - 1])
        
    elif (number_z_stacks - 2 in z_height_remove and 
          number_z_stacks - 1 not in z_height_remove):
        if (number_z_stacks - 1) >= 0:
            z_height_remove.extend([number_z_stacks - 1])

    z_height_remove = expand_removal_indices(z_height_remove, dicom_series.slices)


    # Remove identified slices from all data structures
    dicom_series.prepped_seg = np.delete(dicom_series.prepped_seg, z_height_remove, axis=1)
    dicom_series.prepped_data = np.delete(dicom_series.prepped_data, z_height_remove, axis=1)
    dicom_series.cleaned_data = np.delete(dicom_series.cleaned_data, z_height_remove, axis=1)
    dicom_series.slices = dicom_series.slices - len(z_height_remove)

    dicom_series.image_positions = [item for i, item in enumerate(dicom_series.image_positions) if i not in z_height_remove]
    dicom_series.slice_locations = [item for i, item in enumerate(dicom_series.slice_locations) if i not in z_height_remove]

    return z_height_remove


def estimateValvePlanePosition(dicom_exam):
    """
    Estimate valve plane position in SAX (Short Axis) slices using morphological analysis.
    
    The segmentation network may make myocardium predictions that extend above the valve plane
    (e.g., by segmenting atrium wall), which can cause LV mesh fitting issues. This function
    identifies slices/frames that are above the valve plane so their masks can be ignored
    during LV mesh fitting.
    
    Method:
        Uses morphological analysis to detect where LV myocardium transitions from a closed 
        circle to a C-shape, indicating the approach to the valve plane. The heuristic 
        measures how completely the myocardium surrounds the blood pool.
    
    Args:
        dicom_exam: List of DICOM series objects, each containing:
            - view: string indicating view type ('SAX' for short axis)
            - frames: number of time frames
            - slices: number of z-slices  
            - prepped_seg: 4D segmentation array where:
                - value 2 = myocardium
                - value 3 = blood pool
    
    Modifies:
        For each SAX series in dicom_exam:
            - VP_heuristic2: 2D array (frames x slices) with valve plane estimates
            - slice_above_valveplane: binary array indicating slices above valve plane
    
    Note:
        Currently only uses SAX slices. Could be enhanced with LAX (Long Axis) slice 
        comparison for more accurate valve plane detection.
    """
    for series in dicom_exam:
        if series.view == 'LAX':
            estimateValvePlanePositionLAX(dicom_exam)
        elif series.view == 'SAX':
            # Initialize valve plane heuristic array
            VP_heuristic2 = np.zeros((series.frames, series.slices))
            
            # Analyze each time frame and z-slice
            for time_frame in range(series.frames):
                for z_slice in range(series.slices):
                    # Extract myocardium and blood pool masks
                    myocardium_mask = series.prepped_seg[time_frame, z_slice] == 2
                    blood_pool_mask = series.prepped_seg[time_frame, z_slice] == 3
                    
                    # Create 1-pixel outer boundary of the blood pool using morphological dilation
                    blood_pool_boundary = binary_dilation(blood_pool_mask) * (1 - blood_pool_mask)
                    
                    # Calculate fraction of blood pool boundary that has myocardium
                    # If myocardium completely surrounds blood pool, this approaches 1.0
                    # Add small epsilon values to avoid division by zero
                    myocardium_coverage = ((np.sum(myocardium_mask * blood_pool_boundary) + 0.00001) / 
                                         (np.sum(blood_pool_boundary) + 0.00001))
                    
                    VP_heuristic2[time_frame, z_slice] = myocardium_coverage
            
            # Convert to binary: slices with >98% myocardium coverage are considered below valve plane
            # Use 0.98 threshold rather than 1.0 to allow for occasional missing pixels
            VP_heuristic2 = VP_heuristic2 > 0.98

            series.VP_heuristic1 = VP_heuristic2

            #the second slice after the RV "splits" (when moving from the apex towards the base) is the top LV slice:
            VP_heuristic1 = np.zeros((series.frames, series.slices))
            c_array = np.zeros((series.frames, series.slices))

            for t in range(series.frames):
                for j in range(series.slices):
                    c = len(np.unique(measure.label(series.prepped_seg[t,j]==1, background=0)))
                    c_array[t,j] = c
            
            mean_per_slice = np.mean(c_array, axis=0)

            # Fit a line: x = slice indices, y = mean values
            x = np.arange(len(mean_per_slice))
            slope, intercept, _, _, _ = linregress(x, mean_per_slice)

            # Decide trend
            if slope > 0:
                trend = "ascending"
            else:
                trend = "descending"

            # Find indices where mean >= 3
            eligible_indices = np.where(mean_per_slice >= 3)[0]

            # Remove the first or last eligible index based on trend
            if len(eligible_indices) > 0:
                if trend == "ascending":
                    eligible_indices = eligible_indices[1:]  # Skip first
                else:
                    eligible_indices = eligible_indices[:-1]  # Skip last

            # Initialize heuristic mask
            VP_heuristic1 = np.zeros_like(c_array, dtype=np.uint8)

            # Apply mask
            for j in eligible_indices:
                for t in range(series.frames):
                    VP_heuristic1[t, j] = 1

            VP_heuristic = VP_heuristic1 == 0

            series.VP_heuristic2 = np.logical_not(VP_heuristic2, VP_heuristic)

            # Store binary result indicating slices above valve plane (inverted logic)
            series.slice_above_valveplane = series.VP_heuristic2.astype(int)


def clean_time_frames(dicom_series, slice_threshold = 2,remove_time_steps=None):
    """
    Remove time frames that have too many missing or empty slices.
    
    This function identifies and removes time frames where more than 2 z-slices 
    contain no image data (sum of pixel values = 0). Including such frames decreases the 
    accuracy with which the meshes can be fitted to the segmentation masks.
    
    Args:
        dicom_series: DICOM series object containing:
            - prepped_data: 4D image data array (time x z x height x width)
            - prepped_seg: 4D segmentation array (time x z x height x width)  
            - cleaned_data: 4D image data array (time x z height x height x width)
            - frames: number of time frames

        slice_threshold: threshold of missing slices in order for the time frame 
                        to be removed (default = 2)
        
        remove_time_steps: (opionlat) list of time steps to remove
    
    Returns:
        list: Indices of time frames that were removed
        
    Modifies:
        dicom_series.prepped_seg: Updated with incomplete frames removed
        dicom_series.prepped_data: Updated with incomplete frames removed
        dicom_series.frames: Updated frame count
    """

    if remove_time_steps:
        incomplete_frames = remove_time_steps

    else:
        incomplete_frames = []
        # Check each time frame for missing data
        for time_frame in range(dicom_series.prepped_data.shape[0]):
            missing_slices_count = 0
            
            # Count empty slices in this time frame
            for z_slice in range(dicom_series.prepped_data.shape[1]):
                # Check if slice contains any non-zero data
                if dicom_series.prepped_data[time_frame, z_slice, :, :].sum() == 0:
                    missing_slices_count += 1

                # If more than 2 slices are missing, mark this time frame for removal
                if missing_slices_count > slice_threshold:
                    incomplete_frames.append(time_frame)
                    break
    
    # Remove incomplete time frames from both segmentation and image data
    dicom_series.prepped_seg = np.delete(dicom_series.prepped_seg, incomplete_frames, axis=0)
    dicom_series.prepped_data = np.delete(dicom_series.prepped_data, incomplete_frames, axis=0)
    dicom_series.cleaned_data = np.delete(dicom_series.cleaned_data, incomplete_frames, axis=0)
    dicom_series.frames = dicom_series.frames - len(incomplete_frames)

    keep_indices = [i for i in range(dicom_series.prepped_data.shape[0]) if i not in incomplete_frames]
    dicom_series.image_ids = dicom_series.image_ids[keep_indices]


    return incomplete_frames

def expand_removal_indices(remove_list, n_z_heights):
    """
    Expand a list of z-slice indices to remove into a full removal set:
    - if an index is in the lower half of the stack, remove everything below it down to 0
    - if an index is in the upper half of the stack, remove everything above it up to n_z_heights - 1
    """
    if not remove_list:
        return remove_list

    half = n_z_heights / 2
    expanded = set()

    for idx in remove_list:
        if idx < half:
            expanded.update(range(0, idx + 1))       # cascade down to 0
        else:
            expanded.update(range(idx, n_z_heights))  # cascade up to the top

    return sorted(expanded)

def clean_slices_apex(dicom_series, percentage = 0.2, remove_z_slices = None):
    """
    Remove z-slices at the apex that lack sufficient LV or blood pool segmentation.
    
    This function removes z-slices where either the LV myocardium or blood pool 
    segmentation is missing in more than 20% of time frames. Such slices are 
    typically at the apex where segmentation becomes unreliable or where 
    anatomical structures are no longer present.
    
    Args:
        dicom_series: DICOM series object containing:
            - prepped_seg: 4D segmentation array (time x z height x height x width) where:
                - value 2 = LV myocardium  
                - value 3 = blood pool
            - prepped_data: 4D image data array (time x z height x height x width)
            - cleaned_data: 4D image data array (time x z height x height x width)
            - slices: number of z-slices
            - XYZs: list of spatial coordinates for each slice

        percentage: threshold for number of missing segmentation in order for z slice 
                    to be removed (default 0.2 = 20%)
        
        remove_z_slices: (opionlat) list of z slices to remove
    
    Returns:
        list: Indices of z-slices that were removed
        
    Modifies:
        dicom_series.prepped_seg: Updated with problematic slices removed
        dicom_series.prepped_data: Updated with problematic slices removed
        dicom_series.slices: Updated slice count  
        dicom_series.XYZs: Updated coordinate list
    """
    if remove_z_slices:
        slices_to_remove = remove_z_slices

    else:
        number_time_frames = dicom_series.prepped_seg.shape[0]
        
        # Use percentage (default 20%) of time frames as threshold for determining problematic slices
        threshold = int(percentage * number_time_frames)
        slices_to_remove = []
        
        # Check each z-slice across all time frames
        for z_slice in range(dicom_series.prepped_seg.shape[1]):
            missing_lv_count = 0
            missing_blood_pool_count = 0
            
            # Count missing segmentations across time frames for this slice
            for time_frame in range(number_time_frames):
                # Extract LV myocardium and blood pool masks
                lv_mask = (dicom_series.prepped_seg[time_frame, z_slice, :, :] == 2).astype(np.uint8)
                blood_pool_mask = (dicom_series.prepped_seg[time_frame, z_slice, :, :] == 3).astype(np.uint8)
                MRI_slice = (dicom_series.prepped_data[time_frame, z_slice, :, :] == 3).astype(np.uint8)

                # Count frames where LV myocardium segmentation is absent
                if lv_mask.sum() == 0:
                    missing_lv_count += 1
                
                # Count frames where blood pool segmentation is absent  
                if blood_pool_mask.sum() == 0:
                    missing_blood_pool_count += 1

                # If either structure is missing in too many frames, mark slice for removal
                if missing_lv_count >= threshold or missing_blood_pool_count >= threshold:
                    slices_to_remove.append(z_slice)
                    break

        #Collect potentially missed border slices
        if 1 in slices_to_remove and 0 not in slices_to_remove:
            slices_to_remove.append(0)
            slices_to_remove.sort()

        if 2 in slices_to_remove and (0 not in slices_to_remove or 1 not in slices_to_remove):
            slices_to_remove.extend([0, 1])
            slices_to_remove.sort()

        if dicom_series.slices - 2 in slices_to_remove and dicom_series.slices - 1 not in slices_to_remove:
            slices_to_remove.append(dicom_series.slices - 1)
            slices_to_remove.sort()

        #make sure the extracted slices form a consecutive list
        slices_to_remove = expand_removal_indices(slices_to_remove, dicom_series.slices)


    # Remove problematic slices from all data structures
    dicom_series.prepped_seg = np.delete(dicom_series.prepped_seg, slices_to_remove, axis=1)
    dicom_series.prepped_data = np.delete(dicom_series.prepped_data, slices_to_remove, axis=1)
    dicom_series.cleaned_data = np.delete(dicom_series.cleaned_data, slices_to_remove, axis=1)
    dicom_series.slices = dicom_series.slices - len(slices_to_remove)

    dicom_series.image_positions = [item for i, item in enumerate(dicom_series.image_positions) if i not in slices_to_remove]
    dicom_series.slice_locations = [item for i, item in enumerate(dicom_series.slice_locations) if i not in slices_to_remove]
    
    return slices_to_remove


def postprocess_cleaned_data(dicom_exam) -> None:
    """
    Post-process cleaned DICOM data for each series:
    - Segments the cleaned data at the required resolution.
    - Computes crop centers and applies cropping.
    - Generates 3D world coordinates (X, Y, Z) for each pixel in each slice.
    - Prepares segmented data and mask in the expected format.
    - Applies shape correction for short-axis (SAX) views.

    Parameters:
    -----------
    dicom_exam : Object containing a list of DICOM series objects, each expected to have attributes like
        `cleaned_data`, `pixel_spacing`, `view`, `image_positions`, and `orientation`.
    """

    for series_idx, series in enumerate(dicom_exam.series):

        is_sax = series.view in ['SAX', 'unknown']
        crop_size = dicom_exam.sz

        # Perform segmentation and determine cropping center
        segmented_data, segmentation_mask, center_x, center_y = produce_segmentation_at_required_resolution(
            series.cleaned_data, 
            series.pixel_spacing, 
            is_sax
        )

        # Compute max offset for valid cropping range
        max_offset = min(
            segmentation_mask.shape[2] - crop_size, 
            segmentation_mask.shape[3] - crop_size
        )

        # Clip center coordinates to keep crop within bounds
        center_x = np.clip(center_x - crop_size // 2, 0, max_offset)
        center_y = np.clip(center_y - crop_size // 2, 0, max_offset)
        series.c1, series.c2 = center_x, center_y

        # Generate 3D world coordinates for each slice in the series
        series.XYZs = []
        for slice_idx in range(series.slices):
            height, width = segmentation_mask.shape[-2:]  # Dynamic dimensions

            X, Y, Z = planeToXYZ(
                (height, width),
                series.image_positions[slice_idx],
                series.orientation,
                [1, 1]  # Assuming isotropic in-plane resolution; adjust if needed
            )


            # Crop the coordinate grids
            X_cropped = X[center_y:center_y + crop_size, center_x:center_x + crop_size]
            Y_cropped = Y[center_y:center_y + crop_size, center_x:center_x + crop_size]
            Z_cropped = Z[center_y:center_y + crop_size, center_x:center_x + crop_size]


            # Stack cropped coordinates and flatten to (N, 3)
            xyz_coords = np.stack([X_cropped.ravel(), Y_cropped.ravel(), Z_cropped.ravel()], axis=1)
            series.XYZs.append(xyz_coords)


        # Define slices for cropping
        crop_slice_x = slice(center_x, center_x + crop_size)
        crop_slice_y = slice(center_y, center_y + crop_size)

        # For segmentation masks (before transpose)
        cropped_mask = segmentation_mask[:, :, center_x:center_x + crop_size, center_y:center_y + crop_size]  # (x, y) order

        # After transpose
        series.prepped_seg = np.transpose(cropped_mask, (0, 1, 3, 2))

        # Crop and transpose data to shape (time, slice, y, x)
        series.prepped_seg = np.transpose(
            segmentation_mask[:, :, crop_slice_x, crop_slice_y], 
            (0, 1, 3, 2)
        )
        series.prepped_data = np.transpose(
            segmented_data[:, :, crop_slice_x, crop_slice_y], 
            (0, 1, 3, 2)
        )

        


        # Optional shape correction for short-axis view
        if is_sax:
            series.prepped_seg = simple_shape_correction(series.prepped_seg)


def estimate_MRI_orientation(dicom_exam):
    """
    Estimate cardiac MRI orientation (base-to-apex vs apex-to-base) by analyzing myocardial diameter changes.
    
    This function determines whether the cardiac MRI stack is oriented with the base at the top
    ("base_top") or apex at the top ("apex_top") by analyzing the variation in myocardial 
    diameter across slices. The cardiac base has a larger diameter than the apex,
    so comparing average diameters between the first and second half of slices reveals the orientation.
    
    Algorithm:
    1. For each slice, extract myocardial mask (label = 2)
    2. Calculate center of mass for the myocardial region
    3. Measure diameters in multiple directions (horizontal, vertical, diagonal)
    4. Compare average diameters between first and second half of slice stack
    5. Assign orientation based on which half has larger average diameter
    
    Args:
        dicom_exam: DICOM examination object containing segmentation data.
                   Must have series[0].prepped_seg attribute with shape (time, slices, H, W).
                   The MRI_orientation attribute will be updated with the result.

    """

    for series in dicom_exam:
        if series.view != 'SAX':
            continue  # Only process SAX series
        #collect diameters 
        slice_diameter = []
        for i in range(series.prepped_seg.shape[1]):
            slice = series.prepped_seg[0,i,:,:]
            myo_mask = np.where(slice == 2, 1, 0)

            if not myo_mask.any():
                continue  

            center_y, center_x = center_of_mass(myo_mask)
            cy, cx = int(np.round(center_y)), int(np.round(center_x))

            diameters = []

            # Horizontal diameter
            h_pixels = np.where(myo_mask[cy, :] == 1)[0]
            if len(h_pixels) > 0:
                diameters.append(h_pixels[-1] - h_pixels[0])
            
            # Vertical diameter  
            v_pixels = np.where(myo_mask[:, cx] == 1)[0]
            if len(v_pixels) > 0:
                diameters.append(v_pixels[-1] - v_pixels[0])
            
            # Diagonal diameters
            d1_pixels = np.where(np.diag(myo_mask) == 1)[0]
            if len(d1_pixels) > 0:
                diameters.append((d1_pixels[-1] - d1_pixels[0]) * np.sqrt(2))
            
            d2_pixels = np.where(np.diag(np.rot90(myo_mask)) == 1)[0]
            if len(d2_pixels) > 0:
                diameters.append((d2_pixels[-1] - d2_pixels[0]) * np.sqrt(2))
            
            slice_diameter.append(np.mean(diameters))
        
        #compare diameters in first and second half of the series
        n = series.prepped_seg.shape[1]
        mid = n // 2
        start_avg = np.nansum(slice_diameter[:mid]) / mid
        end_avg = np.nansum(slice_diameter[mid:]) / (n - mid)

        
        #assign orientation to MRI data
        if start_avg > end_avg:
            dicom_exam.MRI_orientation = "base_top"
        elif start_avg < end_avg:
            dicom_exam.MRI_orientation = "apex_top"



# FUNCTIONS FOR LAX CLEANING

def _count_connected_components(mask):
    """
    Count the number of connected components (blobs) in a binary mask.

    Args:
        mask (np.ndarray): 2D binary mask

    Returns:
        int: number of connected components (0 if mask is empty)
    """
    if np.sum(mask) == 0:
        return 0
    labeled = measure.label(mask, background=0)
    return labeled.max()

def _is_contour_curvature_nonmonotone(mask, smoothing_window=5, sign_change_threshold=6,
                                       min_contour_points=20):
    """
    Determine whether the outer contour of a binary mask has a "non-monotone"
    curvature profile.

    An intact LV cross-section (below the valve plane) traces out a roughly
    smooth, convex-ish contour whose curvature has few sign changes. Above
    the valve plane, as the LV cavity merges with / distorts near the
    atrium, the contour tends to develop concave dents and irregular
    wiggles, producing many curvature sign changes along the boundary. We
    use the count of curvature sign changes as a simple proxy for "monotone
    vs. non-monotone" contour shape.

    Args:
        mask (np.ndarray): 2D binary mask (e.g. LV blood pool)
        smoothing_window (int): window size for smoothing contour coordinates
            before differentiating, to suppress pixel-level jaggedness
        sign_change_threshold (int): number of curvature sign changes above
            which the contour is considered non-monotone. This is a heuristic
            and may need tuning against real data.
        min_contour_points (int): minimum number of contour points required
            to attempt a curvature estimate; contours with fewer points are
            considered too small/noisy to evaluate and are not flagged.

    Returns:
        bool: True if the contour is flagged as non-monotone, False otherwise
            (including cases where no reliable contour could be extracted)
    """
    if np.sum(mask) == 0:
        return False

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
    if not contours:
        return False

    # Use the largest contour in case of stray noise pixels
    contour = max(contours, key=cv2.contourArea).squeeze()
    if contour.ndim != 2 or len(contour) < max(min_contour_points, smoothing_window * 2):
        return False

    x = contour[:, 0].astype(float)
    y = contour[:, 1].astype(float)

    # Smooth coordinates (wrap mode since the contour is a closed loop)
    x = uniform_filter1d(x, size=smoothing_window, mode='wrap')
    y = uniform_filter1d(y, size=smoothing_window, mode='wrap')

    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    # Discrete curvature: kappa = (x'y'' - y'x'') / (x'^2 + y'^2)^1.5
    denom = (dx ** 2 + dy ** 2) ** 1.5
    denom[denom == 0] = 1e-8
    curvature = (dx * ddy - dy * ddx) / denom

    signs = np.sign(curvature)
    signs = signs[signs != 0]
    if len(signs) < 2:
        return False

    sign_changes = np.sum(np.diff(signs) != 0)


    return sign_changes 


def estimateValvePlanePositionLAX(dicom_exam, myocardium_label=2, bloodpool_label=3,
                                   curvature_smoothing_window=5, curvature_sign_change_threshold=6):
    """
    Estimate valve plane position in LAX (Long Axis) slices.

    Unlike the SAX heuristic (which relies on myocardium closing into a ring
    around the blood pool), LAX cross-sections don't have that ring
    structure, so a different pair of heuristics is used per (time, slice):

      1. Split heuristic: the LV blood pool mask breaks into 2+ connected
         components. This tends to happen above the valve plane, where the
         LV cavity separates from / is interrupted by the atrium or valve
         structures in the 2D LAX slice.
      2. Curvature heuristic: the blood pool contour's curvature is
         non-monotone (many sign changes), indicating an irregular,
         non-convex boundary shape rather than a single smooth LV cavity
         outline.

    A (time, slice) combination is flagged as "above valve plane" if either
    heuristic fires. The resulting binary array follows the same convention
    as the SAX case (1 = above valve plane) and is intended to be passed to
    the existing `clean_slices_base`, e.g. with `percentage=0.3` to match
    a "more than 30% of time steps" removal criterion.

    Args:
        dicom_exam: List of DICOM series objects, each containing:
            - view: string indicating view type ('LAX' for long axis)
            - frames: number of time frames
            - slices: number of z-slices
            - prepped_seg: 4D segmentation array where (by default):
                - value 2 = myocardium
                - value 3 = blood pool
        myocardium_label (int): label value for myocardium (kept for
            signature symmetry with the SAX function / potential future use)
        bloodpool_label (int): label value for LV blood pool — VERIFY this
            against your actual class indices, since LAX and SAX checkpoints
            may use different label orderings.
        curvature_smoothing_window (int): smoothing window passed to the
            curvature heuristic
        curvature_sign_change_threshold (int): sign-change threshold passed
            to the curvature heuristic

    Modifies:
        For each LAX series in dicom_exam:
            - slice_above_valveplane: binary array (frames x slices), 1 where
              either heuristic fired for that (time, slice)
            - LAX_split_components: int array (frames x slices) with the raw
              connected-component count, for debugging/inspection
            - LAX_curvature_flag: bool array (frames x slices) with the raw
              curvature heuristic result, for debugging/inspection
    """
    for series in dicom_exam:
        if series.view != 'LAX':
            continue

        split_components = np.zeros((series.frames, series.slices), dtype=int)
        curvature_flag = np.zeros((series.frames, series.slices), dtype=bool)

        for t in range(series.frames):
            for j in range(series.slices):
                bloodpool_mask = series.prepped_seg[t, j] == bloodpool_label

                split_components[t, j] = _count_connected_components(bloodpool_mask)
                curvature_flag[t, j] = _is_contour_curvature_nonmonotone(
                    bloodpool_mask,
                    smoothing_window=curvature_smoothing_window,
                    sign_change_threshold=curvature_sign_change_threshold,
                )


        split_flag = split_components > 1
        #above_valveplane = np.logical_or(split_flag, curvature_flag).astype(int)

        above_valveplane = split_flag

        series.slice_above_valveplane = above_valveplane
        series.LAX_split_components = split_components
        series.LAX_curvature_flag = curvature_flag
