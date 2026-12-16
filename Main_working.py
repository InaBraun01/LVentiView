import sys
import os
import _pickle as pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import csv
import ast
import time
import cProfile
import gc
import torch
from scipy.ndimage import zoom, label

from Python_Code.DicomExam import DicomExam
from Python_Code.Utilis.analysis_utils import (
    compute_cardiac_parameters,
    analyze_mesh_volumes,
    meshes_compute_thickness_map,
    seg_masks_compute_thickness_map,
    seg_masks_compute_aha16_thickness
)
from Python_Code.Segmentation import segment
from Python_Code.Utilis.load_DicomExam import loadDicomExam
from Python_Code.Mesh_fitting import fit_mesh
from Python_Code.Utilis.clean_MRI_utils import estimateValvePlanePosition , estimate_MRI_orientation

from Python_Code.Utilis.folder_utils import generate_exam_folders

local_path    = os.getcwd()


### MAKE SURE THIS IMPORTS ALL OF THE PYTHON CODE FROM THE FOLDER PYTHON_CODE_WORKING



# data_dir = "/data/fpb/ibraun/Code/paper_volume_calculation/Monkey_data/"

#data_dir = "/data/fpb/ibraun/Code/paper_volume_calculation/UMG_data/Test_Scans/Schlechte_Quali_SAX/DICOM/00000895/AAB758C6"

data_dir ='/data/fpb/ibraun/Code/paper_volume_calculation/UMG_data/Test_Scans/Normalbefund_mit_Perikarderguss/DICOM/0000ABDC/AAF0E4F5' 

# data_dir = "/data/fpb/ibraun/Code/paper_volume_calculation/UMG_data/Test_Scans/Normalbefund_LAX_mit_ohne_Artefakt/DICOM/0000A1B2/AA0F5F8A"

output_folder = "/data/fpb/ibraun/Code/paper_volume_calculation/outputs_UMG/Test_Time_Augmentation"



#Almoehi
# datasets = ["Time_1_mac_1008","Time_2_mac_1020","Time_3_mac_1026","Time_4_mac_1036","Time_5_mac_1048","Time_6_mac_1053"]

# datasets = ["Time_6_mac_1053"]



# #Arian
# datasets = ["Time_1_mac_1024", "Time_2_mac_1031", "Time_3_mac_1046", "Time_4_mac_1058", "Time_5_mac_1063", "Time_6_mac_1067"]

# #Aerwin
# datasets = ["Time_1_mac_1009", "Time_2_mac_1021", "Time_3_mac_1030", "Time_4_mac_1037", "Time_5_mac_1049", "Time_6_mac_1054"]

# #Atze
# datasets = ["Time_1_mac_1025", "Time_2_mac_1032", "Time_3_mac_1047", "Time_4_mac_1059", "Time_5_mac_1064", "Time_6_mac_1068"]

# #Bjarno
# datasets = ["Time_1_mac_1010", "Time_2_mac_1022", "Time_3_mac_1033", "Time_4_mac_1050", "Time_5_mac_1051", "Time_6_mac_1057"]
  

datasets = ["AA0001D2"]

# datasets = ["AADC66BE"]

# Define valid stages
valid_stages = {"all", "meshing", "segmentation"}

if len(sys.argv) > 1:
    stage = sys.argv[1].lower()
    if stage in valid_stages:
        if stage == "all":
            print("Running Segmentation and Mesh Fitting...")
        elif stage == "meshing":
            print("Running Meshing Fitting...")
        elif stage == "segmentation":
            print("Running Segmentation...")
    else:
        print(f"Invalid stage: {stage}")
        print(f"Please choose one of: {', '.join(valid_stages)}")
	
else:
    stage = "all"
    print("Running Segmentation and Mesh Fitting...")

for index,dataset_to_use in enumerate(datasets): 

    print(f"Processing Data from: {dataset_to_use}")

    # input_folder = os.path.join(data_dir,pathology[index])
    # input_path = os.path.join(input_folder, dataset_to_use)


    input_path = os.path.join(data_dir, dataset_to_use)

    output_path = os.path.join(output_folder, dataset_to_use)


    if stage == "all" or stage == "segmentation":
        print("Loading DICOM data...")
        #de = loadDicomExam(input_path,output_folder)

        #Load MRI data as object of type DicomExam
        de = DicomExam(input_path,output_folder)

        for series in de: 
            print(de.series)

        # for series in de.series:
        #     print(series.view)
        #     print(series)

        # sys.exit()

        start_time = time.time()
        #Segment MRI data
        print("Running segmentation...")

        try:
            segment(de)
        except Exception as e:
            print(f"Error occurred while segmenting: {e}")

        end_time = time.time()

        print(end_time - start_time)

        print(f"Segmentation Time: {end_time-start_time}")

        print("Save Visualization of Segmentation Results ..")
        #Save a visualisation of the full MRI data with the generated segmentation masks
        de.save_images()

        print("Estimating valve plane position...")
        #Estimate the planes lying above the LV base
        estimateValvePlanePosition(de)

        print("Estimating landmarks...")
        #Calculate landmarks
        de.estimate_landmarks()

        # print("Cleaning data...")
        # #Clean MRI data based on Segmentations
        # de.clean_data()

        print("Estimate MRI orientation...")
        estimate_MRI_orientation(de)


        # print("Save Cleaned Visualization of Segmentation Results ..")
        # #Save a visualisation of the cleaned MRI data with the generated segmentation masks
        # de.save_images(prefix='cleaned')

    
        print("Analyse segmentation masks...")
        compute_cardiac_parameters(de,'seg')

        # output_path = os.path.join(output_folder, dataset_to_use, "Analysis_Simpson_Method/Segmentation_Mask/ED_ES_state.csv")

        # df = pd.read_csv(output_path)

        # ED_time = int(df.loc[df['Parameter'] == 'EDV', 'Time_step'].iloc[0])
        # ES_time = int(df.loc[df['Parameter'] == 'ESV', 'Time_step'].iloc[0])

        #seg_masks_compute_thickness_map(de)

        # seg_masks_compute_aha16_thickness(de, times=[ED_time, ES_time])

        print("Saving analysis object...")
        #Save object of type DicomExam as pickel file
        de.save()



    if stage == "meshing":

        print("Loading Segmentation from (already segmented) DicomExam")
        de = loadDicomExam(input_path,output_folder)

        # #Choose the SAX series as the series containing more slices
        # series_list = [de.series[0], de.series[1]]

        # selected_series = max(series_list, key=lambda s: s.data.shape[1])

        # print(f"Selected series with shape: {selected_series.data.shape}")

        # print(indices)
        # id_list = selected_series.image_ids   # nested list, len 20 x 11
        # mri_data = selected_series.data           # array shape (20, 11, 256, 256)
        # seg_mask = selected_series.seg             # array shape (20, 11, 256, 256)
    

        # for target in indices:
        #     result = next(
        #         ((i, j)
        #         for i, sublist in enumerate(id_list)
        #         for j, val in enumerate(sublist)
        #         if val == target),
        #         None
        #     )
        #     if result is None:
        #         print(f"{target} not found, skipping")
        #         continue
        #     i, j = result
        #     mri_image = mri_data[i, j]
        #     seg_image = seg_mask[i, j]

        #     print(target)
        #     print(mri_image.shape)
        #     print(seg_image.shape)

        #     mri_save_path = os.path.join(seg_masks_folder, f"mri_data_{target}.npy")
        #     np.save(mri_save_path, mri_image)
        #     print(f"Saved {mri_save_path} with shape {mri_image.shape}")

        #     seg_save_path = os.path.join(seg_masks_folder, f"seg_mask_{target}.npy")
        #     np.save(seg_save_path, seg_image)
        #     print(f"Saved {seg_save_path} with shape {seg_image.shape}")


        # continue




    if stage == "all" or stage == "meshing":

        #Remove all meshes previously fitted to the segmentation masks
        de.fitted_meshes = {}

        start_time = time.time()
        print("Running Mesh Fitting...")
        df_end_dice = fit_mesh(
            de,
            fitting_steps=5000, 
            time_frames_to_fit= [11],#"all",

        )
        end_time = time.time()

        # The loop continues with the next i automatically
        print(f"Myocardium Dice: {df_end_dice['Myocardium Dice'].mean():.3f}")
        print(f"Blood Pool Dice: {df_end_dice['Blood pool dice'].mean():.3f}")
        print(f"Fitting took: {end_time - start_time:.3f}s")

        with open(de.folder['base'] +"/fitting_time.csv", "w") as f:
            f.write(f"{end_time - start_time:.3f}\n")


        print("Save Visualization of Generated Meshes ..")
        #Save a visualisation of the sliced mesh overlying the cleaned MRI images
        de.save_images(use_mesh_images=True)

        print("Analyzing Sliced Mesh ...")
        #Analysis and Plots various cardiac parameters calculated from voxelized and sliced mesh
        compute_cardiac_parameters(de,'mesh')

        print("Analyzing Volumetric Meshes ...")
        #Analysis and Plots various cardiac parameters calculated directly from the volumetric mesh
        analyze_mesh_volumes(de) #need to implement plotting


        try:
            print("Calculate Local Thickness...")
            meshes_compute_thickness_map(de)
        except Exception as e:
           print(f"Error in Dataset {dataset_to_use}: {e}")

        print("Saving Analysis Object...")
        #Save object of type DicomExam as pickel file
        de.save()

    # del de
    # del df_end_dice  # if this is a DataFrame stored on GPU (unlikely, but safe)
    # torch.cuda.empty_cache()
    # gc.collect()



