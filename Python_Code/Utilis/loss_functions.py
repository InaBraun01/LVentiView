import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

def meshFittingLoss(pred, modes, global_shifts, slice_shifts, rots, target,
                    modes_weigth,
                    global_shifts_weight,
                    slice_shifts_weight,
                    rotations_weight,
                    myo_weight,
                    bp_weight,
                    dicom_exam,
                    slice_weights=1):
    """
    Compute mesh fitting loss for cardiac segmentation with shape model regularization.
    
    This function calculates the total loss for mesh-based cardiac segmentation,
    combining data fitting terms with regularization terms for shape model parameters.
    
    Args:
        pred (torch.Tensor): Predicted segmentation masks 
        modes (torch.Tensor): Shape model mode coefficients 
        global_shifts (torch.Tensor): Global translation parameters
        slice_shifts (torch.Tensor): Per-slice translation parameters
        rots (torch.Tensor): Rotation parameters
        target (torch.Tensor): Ground truth segmentation masks 
        modes_weigth (float): Weight for shape modes regularization
        global_shifts_weight (float): Weight for global shift regularization
        slice_shifts_weight (float): Weight for slice shift regularization
        rotations_weight (float): Weight for rotation regularization
        myo_weight (float): Weight for myocardium segmentation loss
        bp_weight (float): Weight for blood pool segmentation loss
        slice_weights (float or torch.Tensor): Per-slice weighting factors
    
    Returns:
        tuple: (data_loss, modes_loss, global_shift_loss, rotation_loss, slice_shift_loss)
            - data_loss: Main segmentation loss (Dice)
            - modes_loss: Regularization loss for shape mode coefficients
            - global_shift_loss: Regularization loss for global translations
            - rotation_loss: Regularization loss for rotations
            - slice_shift_loss: Regularization loss for slice translations
    """

    dice_losses = []
    mode_losses = []
    global_shift_losses = []
    rotation_losses = []
    slice_shift_losses = []

    for index,time_step in enumerate(dicom_exam.time_frames_to_fit):

        # #Remove batch and channel dimensions
        # arr1 = pred[index][:,:1][0, 0].cpu().detach().numpy()  # (265, 265, 16)
        # arr2 = target[:,:1,:,:,:,time_step][0, 0].cpu().detach().numpy()  # (265, 265, 16)

        # fig, axes = plt.subplots(2, 16, figsize=(24, 5))

        # for i in range(16):
        #     # First array
        #     im1 = axes[0, i].imshow(arr1[:, :, i], cmap="gray")
        #     axes[0, i].set_title(f"Slice {i+1}")
        #     axes[0, i].axis("off")

        #     # Second array
        #     im2 = axes[1, i].imshow(arr2[:, :, i], cmap="gray")
        #     axes[1, i].axis("off")

        # # Add colorbars
        # fig.colorbar(im1, ax=axes[0, :].tolist(), shrink=0.7)
        # fig.colorbar(im2, ax=axes[1, :].tolist(), shrink=0.7)

        # plt.tight_layout()
        # plt.savefig("test_myo.png")


        # #Remove batch and channel dimensions
        # arr1 = pred[index][:,1:][0, 0].cpu().detach().numpy()  # (265, 265, 16)
        # arr2 = target[:,1:,:,:,:,time_step][0, 0].cpu().detach().numpy()  # (265, 265, 16)

        # fig, axes = plt.subplots(2, 16, figsize=(24, 5))

        # for i in range(16):
        #     # First array
        #     im1 = axes[0, i].imshow(arr1[:, :, i], cmap="gray")
        #     axes[0, i].set_title(f"Slice {i+1}")
        #     axes[0, i].axis("off")

        #     # Second array
        #     im2 = axes[1, i].imshow(arr2[:, :, i], cmap="gray")
        #     axes[1, i].axis("off")

        # # Add colorbars
        # fig.colorbar(im1, ax=axes[0, :].tolist(), shrink=0.7)
        # fig.colorbar(im2, ax=axes[1, :].tolist(), shrink=0.7)

        # plt.tight_layout()
        # plt.savefig("test_bp.png")

        # sys.exit()


        # #calculate dice loss for myocardium
        d0 = one_minus_dice_loss(pred[index][:,:1], target[:,:1,:,:,:,time_step], slice_weights) * myo_weight 
        #calculate dice loss for blood pool
        d1 = one_minus_dice_loss(pred[index][:,1:], target[:,1:,:,:,:,time_step], slice_weights) * bp_weight 



        # print(torch.sum(pred[index][:,1:]))
        # print(torch.sum(target[:,:1,:,:,:,time_step]))
        
        # Combine segmentation losses
        d_loss = d0 + d1
        
        # Calculate regularization losses for shape model parameters
        modes_loss = torch.mean(modes[:,:,index]**2) * modes_weigth
        global_shift_loss = torch.mean(global_shifts[:,:,:,index]**2) * global_shifts_weight
        slice_shift_loss = torch.mean(slice_shifts[index]**2) * slice_shifts_weight
        rotation_loss = torch.mean(rots[:,:,:,index]**2) * rotations_weight

        dice_losses.append(d_loss)
        mode_losses.append(modes_loss)
        global_shift_losses.append(global_shift_loss)
        rotation_losses.append(rotation_loss)
        slice_shift_losses.append(slice_shift_loss)

        
    return dice_losses, mode_losses, global_shift_losses, rotation_losses, slice_shift_losses


def one_minus_dice_loss(pred, target, slice_weights=1):
    """
    Compute Dice loss for segmentation evaluation.
    
    The Dice loss is computed as 1 - Dice coefficient, where the Dice coefficient
    measures the overlap between predicted and target segmentation masks.
    
    Args:
        pred (torch.Tensor): Predicted segmentation probabilities/masks
                            Shape: (batch, channels, height, width, depth)
        target (torch.Tensor): Ground truth segmentation masks  
                              Shape: (batch, channels, height, width, depth)
        slice_weights (float or torch.Tensor): Weighting factor for different slices
    
    Returns:
        torch.Tensor: Mean Dice loss across all samples and channels
        
    Note:
        - Small epsilon (0.00001) added to numerator and denominator for numerical stability
        - Loss is averaged across all spatial dimensions (0,1,2,3)
        - Final loss is weighted by slice_weights parameter
    """
    # Calculate intersection (numerator of Dice coefficient)
    # Sum over batch, channel, height, width dimensions
    numerator = 2 * torch.sum(pred * target, axis=(0,1,2,3))

    # Calculate union (denominator of Dice coefficient) 
    # Sum of predicted and target masks
    denominator = torch.sum(pred + target, axis=(0,1,2,3))

    # if np.unique(numerator.cpu().detach().numpy()) == [0.]:
    #     dloss = torch.tensor(0.0)
    # else:
    # Compute Dice coefficient with numerical stability
    # Add small epsilon to avoid division by zero
    dloss = (numerator + 0.00001) / (denominator + 0.00001)

    
    # Convert to loss (1 - Dice coefficient) and apply slice weighting
    dloss = (1 - dloss) * slice_weights
    
    # Return mean loss across all computed values
    return torch.mean(dloss)