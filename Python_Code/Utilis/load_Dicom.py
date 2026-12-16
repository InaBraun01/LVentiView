import os,sys
import pydicom
import numpy as np


def classify_series_folder(folder):
    files = get_sorted_dicom_filenames(folder)
    ds = pydicom.read_file(files[0], force=True)
    
 
    slice_locations = ds.get('ImageOrientationPatient', '?')
    
    print(f"Folder: {os.path.basename(folder)}")
    print(f"  Orientation       : {slice_locations}")
    
    return 0

def dataArrayFromDicom(PathDicom, z_height_remove= None, time_frame_remove = None, multifile='unknown', multi_folder = False):
    """
    Load image data from DICOM files in either single-file or multi-file format.

    Parameters:
        PathDicom (str): Path to the DICOM directory or file.
        multifile (bool or 'unknown'): If 'unknown', function will auto-detect format.

    Returns:
        tuple: Contains image data array, pixel spacing, image IDs, directory metadata,
               slice locations, trigger times, image positions, is3D flag, and multifile flag.
    """
    if multifile == 'unknown':
        
        lstFilesDCM = get_sorted_dicom_filenames(PathDicom)  # get list of sorted DICOM files

        if len(lstFilesDCM) >= 3:  # multiple images assumed
            multifile = True
        else:
            multifile = False

    if multifile == True:

        if multi_folder:

            # Sort folders by z position (ImagePositionPatient z-coordinate)
            def get_z_position(folder):
                files = get_sorted_dicom_filenames(folder)
                ds = pydicom.dcmread(files[0], force=True)
                return float(ds.ImagePositionPatient[2])

            parent_folder = "/data/fpb/ibraun/Code/paper_volume_calculation/UMG_data/Test_Scans/Normalbefund_mit_Perikarderguss/DICOM/0000ABDC/AAF0E4F5/AA0001D2"
            #parent_folder = "/data/fpb/ibraun/Code/paper_volume_calculation/UMG_data/Test_Scans/Schlechte_Quali_SAX/DICOM/00000895/AAB758C6/AAE57A14"

            sax_folders = sorted([
                os.path.join(parent_folder, f) 
                for f in os.listdir(parent_folder) 
                if os.path.isdir(os.path.join(parent_folder, f))
            ])

            sax_folders = ['0000B9CF', '0000CE0B', '0000D06C', '0000D7B3', '0000D7D0', '000001AD', '00002C76', '00004DF2', '00007D98', '000054DB', '000072B6', '000091E2', '00008338', '00008627']

            sax_folders = [os.path.join(parent_folder, folder) for folder in sax_folders]

            sax_folders_sorted = sorted(sax_folders, key=get_z_position)


            return load_multi_folder_sax(sax_folders_sorted)

        else:
            return dataArrayFromDicomFolder(PathDicom, z_height_remove, time_frame_remove)
    
    elif multifile == False:


        return dataArrayFromDicomSingleFile(PathDicom)
    else:
        print('error, "multifile" should be True or False, got:', multifile)
        return None

# def dataArrayFromDicom(
#     PathDicom,
#     z_height_remove=None,
#     time_frame_remove=None,
#     sax_folders=None,
#     multifile='unknown'
# ):

#     """
#     Load image data from DICOM files in either single-file
#     or multi-file format.

#     sax_folders:
#         Optional list of folders containing individual SAX slices.
#         If provided, load these folders as a multifolder SAX series.
#     """

#     # Multifolder SAX series
#     if sax_folders is not None:

#         return load_multi_folder_sax(sax_folders)

#     # Detect single-file vs multi-file format
#     if multifile == 'unknown':

#         lstFilesDCM = get_sorted_dicom_filenames(PathDicom)

#         multifile = len(lstFilesDCM) >= 3

#     if multifile:

#         return dataArrayFromDicomFolder(
#             PathDicom,
#             z_height_remove,
#             time_frame_remove
#         )

#     elif not multifile:

#         return dataArrayFromDicomSingleFile(PathDicom)

#     else:
#         raise ValueError(
#             f"Invalid multifile value: {multifile}"
#         )

def get_sorted_dicom_filenames(dicom_path):
    """
    Return a sorted list of valid DICOM file paths, excluding hidden and GIF files.

    Parameters:
        dicom_path (str): Path to the DICOM folder.

    Returns:
        list: Sorted list of valid DICOM file paths.
    """
    return sorted(
        os.path.join(dirpath, f)
        for dirpath, _, files in os.walk(dicom_path)
        for f in files
        if not f.startswith('.') and not f.endswith('.gif')
    )

import os
import numpy as np

# def load_multi_folder_sax(sax_folders, z_height_remove=None, time_frame_remove=None):
#     """
#     Load a SAX series split across multiple folders (one z-slice per folder)
#     and combine them into the standard (time, z, y, x) format.

#     Parameters:
#         sax_folders (list of str): Ordered list of folder paths, one per z-slice.
#                                    Should be sorted in the correct z order (apex to base or vice versa).
#     Returns:
#         Same tuple as dataArrayFromDicomFolder
#     """
#     all_data, all_positions, all_locations = [], [], []

#     for folder in sax_folders:
#         data, ConstPixelSpacing, image_ids, dicom_dir_details, slice_locations, trigger_times, image_positions, is3D, multifile = \
#             dataArrayFromDicomFolder(folder)
#         # data shape: (time, 1, y, x)
#         all_data.append(data)
#         all_positions.append(image_positions[0])
#         all_locations.append(slice_locations[0])

#     # Stack along z axis → (time, z, y, x)
#     combined_data = np.concatenate(all_data, axis=1)

#     # # Recalculate z spacing from ImagePositionPatient
#     # z_positions = sorted([float(pos[2]) for pos in all_positions])
#     # z_spacing = round(float(np.mean(np.diff(z_positions))), 4)
#     # ConstPixelSpacing = (z_spacing, ConstPixelSpacing[1], ConstPixelSpacing[2])

#     # print("Modified")
#     # print(ConstPixelSpacing)
#     # sys.exit()


#     combined_image_positions = all_positions
#     combined_slice_locations = all_locations

#     if z_height_remove:
#         combined_data = np.delete(combined_data, z_height_remove, axis=1)
#         combined_image_positions = [item for i, item in enumerate(combined_image_positions) if i not in z_height_remove]
#         combined_slice_locations = [item for i, item in enumerate(combined_slice_locations) if i not in z_height_remove]

#     if time_frame_remove:
#         combined_data = np.delete(combined_data, time_frame_remove, axis=0)

#     # 1) Left-right flip (flip along W, the last axis)
#     #combined_data = np.flip(combined_data, axis=3).copy()

#     # # 2) Up-down flip (flip along H, the second-to-last axis)
#     # combined_data = np.flip(combined_data, axis=2).copy()

#     # # 3) Both (flip along H and W, equals a 180° rotation)
#     # combined_data = np.flip(combined_data, axis=(2, 3)).copy()
    
#     return combined_data, ConstPixelSpacing, image_ids, dicom_dir_details, combined_slice_locations, trigger_times, combined_image_positions, is3D, multifile


# def dataArrayFromDicomFolder(PathDicom, z_height_remove=None, time_frame_remove=None, series_description=None):
#     """
#     Load 4D image data (time, z, y, x) from a folder of DICOM files.

#     Parameters:
#         PathDicom (str): Path to the DICOM directory.
#         z_height_remove (list): Indices of slice locations to remove.
#         time_frame_remove (list): Indices of time frames to remove.

#     Returns:
#         tuple: image data array, pixel spacing, image IDs, metadata dictionary,
#                slice locations, trigger times, image positions, is3D flag, multifile flag.
#     """
#     import pandas as pd

#     lstFilesDCM = get_sorted_dicom_filenames(PathDicom)

#     # ---------- Identify and select DICOM series ----------
#     records = []

#     for f in lstFilesDCM:

#         ds = pydicom.dcmread(
#             f, force=True, stop_before_pixels=True
#         )

#         uid = str(ds.get('SeriesInstanceUID', '')).strip()

#         if not uid:
#             continue

#         desc = str(ds.get('SeriesDescription', '')).strip()

#         # Optional filtering by SeriesDescription prefix
#         if series_description is not None:
#             if not desc.lower().startswith(series_description.lower()):
#                 continue

#         records.append((
#             ds.get('InstanceNumber', '?'),
#             ds.get('SeriesNumber', '?'),
#             uid,
#             ds.get('SliceLocation', '?'),
#             ds.get('TriggerTime', '?'),
#             f,
#             desc
#         ))

#     if not records:
#         raise ValueError(
#             f"No matching DICOM files found in {PathDicom}"
#         )

#     # Check that all selected files belong to exactly one series
#     unique_uids = set(row[2] for row in records)

#     if len(unique_uids) != 1:
#         raise ValueError(
#             f"Expected exactly one SeriesInstanceUID, "
#             f"but found {len(unique_uids)}: {unique_uids}. "
#             f"Please specify a series_description to select one series."
#         )

#     series_uid = next(iter(unique_uids))

#     df = pd.DataFrame(
#         records,
#         columns=[
#             'InstanceNumber', 'SeriesNumber', 'SeriesUID',
#             'location', 'ttime', 'file', 'Description'
#         ]
#     )

#     series_number = df['SeriesNumber'].iloc[0]
#     actual_description = df['Description'].iloc[0]

#     print(
#         f"Using Series {series_number}: "
#         f"'{actual_description or 'No description'}'"
#     )
#     print(f"SeriesInstanceUID: {series_uid}")
#     print(f"Number of DICOM files: {len(df)}")

#     # Remove temporary description column
#     df = df.drop(columns=['Description'])


#     df = df[df['location'] != '?'].copy()
#     df = df[df['ttime'] != '?'].copy()
#     df['location'] = df['location'].astype(float)
#     df['ttime']    = df['ttime'].astype(float)
#     df = df.sort_values(['location', 'ttime']).reset_index(drop=True)

#     print(f"Using series {df['SeriesNumber'].iloc[0]} ('{series_description}'): {len(df)} files")

#     # ---------- Reference file from the SAME series ----------
#     RefDs = pydicom.dcmread(df['file'].iloc[0], force=True)
#     _ = RefDs.PixelSpacing   # raises if missing

#     # Assign phase index within each slice location
#     df['phase'] = df.groupby('location').cumcount()

#     n_phases        = int(df['phase'].max() + 1)
#     slice_locations = sorted(df['location'].unique())
#     trigger_times   = sorted(df['ttime'].unique())  # kept for return value compatibility

#     print(f"Phases per slice:\n{df.groupby('location')['phase'].max() + 1}")
#     print(f"Matrix: {n_phases} phases x {len(slice_locations)} slices")

#     # ---------- Metadata dictionary ----------
#     dicom_dir_details = {
#         'SliceLocation':    RefDs.get('SliceLocation', '?'),
#         'InstanceNumber':   RefDs.get('InstanceNumber', '?'),
#         'ImageSize':        RefDs.pixel_array.shape,
#         'ImagePosition':    RefDs.get('ImagePositionPatient', '?'),
#         'ImageOrientation': RefDs.get('ImageOrientationPatient', '?'),
#         'PatientPosition':  RefDs.get('PatientPosition', '?'),
#         'X,Y PixelSpacing': RefDs.get('PixelSpacing', '?'),
#         'Z PixelSpacing':   RefDs.get('SliceThickness', '?'),
#     }

#     # Pixel spacing (Z, Y, X)
#     ConstPixelSpacing = (
#         float(RefDs.SliceThickness),
#         float(RefDs.PixelSpacing[0]),
#         float(RefDs.PixelSpacing[1]),
#     )

#     # ---------- Allocate arrays ----------
#     data            = np.zeros((n_phases, len(slice_locations), int(RefDs.Rows), int(RefDs.Columns)),
#                                dtype=RefDs.pixel_array.dtype)
#     placement       = np.zeros((n_phases, len(slice_locations)), dtype=int)
#     image_ids       = np.zeros((n_phases, len(slice_locations)), dtype=int)
#     image_positions = [None] * len(slice_locations)

#     loc_index = {loc: i for i, loc in enumerate(slice_locations)}

#     # ---------- Fill ----------
#     for _, row in df.iterrows():
#         ds = pydicom.dcmread(row['file'], force=True)
#         z = loc_index[row['location']]
#         t = int(row['phase'])
#         if ds.pixel_array.shape == (int(RefDs.Rows), int(RefDs.Columns)):
#             data[t, z]      = ds.pixel_array
#             placement[t, z] = 1
#             image_ids[t, z] = int(row['InstanceNumber']) if row['InstanceNumber'] != '?' else 0
#             image_positions[z] = ds.get('ImagePositionPatient', '?')

#     empty = (placement == 0).sum()
#     print(f"Empty cells after loading: {empty} / {placement.size}")

#     # ---------- Optional: remove z heights and time frames ----------
#     if z_height_remove:
#         data            = np.delete(data, z_height_remove, axis=1)
#         image_ids       = np.delete(image_ids, z_height_remove, axis=1)
#         image_positions = [p for i, p in enumerate(image_positions) if i not in z_height_remove]
#         slice_locations = [s for i, s in enumerate(slice_locations) if i not in z_height_remove]

#     if time_frame_remove:
#         data      = np.delete(data, time_frame_remove, axis=0)
#         image_ids = np.delete(image_ids, time_frame_remove, axis=0)

#     is3D      = False
#     multifile = True

#     # 1) Left-right flip (flip along W, the last axis)
#     # data = np.flip(data, axis=3).copy()

#     # # 2) Up-down flip (flip along H, the second-to-last axis)
#     # data = np.flip(data, axis=2).copy()

#     # # 3) Both (flip along H and W, equals a 180° rotation)
#     data = np.flip(data, axis=(2, 3)).copy()
    

#     return data, ConstPixelSpacing, image_ids, dicom_dir_details, slice_locations, trigger_times, image_positions, is3D, multifile


# from collections import Counter


# def is_valid_mri_slice(ds, threshold=0.1):
#     """Filtert Junk-Dateien (Screenshots, Berichte, zu dunkle Bilder)."""
#     try:
#         # Filter nach DICOM-Typ
#         img_type = ds.get("ImageType", [])
#         if any(x in img_type for x in ['DERIVED', 'SECONDARY', 'SCREENSHOT']):
#             return False

#         # Filter nach Varianz (schließt fast schwarze Bilder aus)
#         if not hasattr(ds, 'pixel_array'):
#             return False
#         if np.std(ds.pixel_array) < threshold:
#             return False

#         return True

#     except:
#         return False


# def dataArrayFromDicomFolder(PathDicom, z_height_remove=None, time_frame_remove=None):
#     file_list = [os.path.join(PathDicom, f) for f in os.listdir(PathDicom) if f.lower().endswith('.dcm')]

#     all_data = []
#     series_counts = Counter()

#     print(f"Analysiere {len(file_list)} Dateien...")

#     # --- SCHRITT 1: Alle Metadaten lesen und Serie bestimmen ---
#     for f in file_list:
#         try:
#             ds = pydicom.read_file(f)
#             if is_valid_mri_slice(ds):
#                 # Wir merken uns die SeriesNumber (z.B. 6 oder 7)
#                 series_num = ds.get("SeriesNumber", "Unknown")
#                 loc = round(float(ds.get('SliceLocation', 0)), 2)
#                 t_val = float(ds.get('TriggerTime', ds.get('InstanceNumber', 0)))

#                 all_data.append({
#                     'file': f,
#                     'series': series_num,
#                     'loc': loc,
#                     'time': t_val,
#                     'pixel': ds.pixel_array,
#                     'pos': ds.get('ImagePositionPatient', [0, 0, 0])
#                 })
#                 series_counts[series_num] += 1
#         except:
#             continue

#     if not all_data:
#         print("Keine validen MRT-Daten gefunden.")
#         return None

#     # --- SCHRITT 2: Nur die Haupt-Serie behalten ---
#     # Die Serie mit den meisten Bildern ist unser 4D-MRT
#     main_series = series_counts.most_common(1)[0][0]
#     valid_data = [d for d in all_data if d['series'] == main_series]

#     print(f"Haupt-Serie identifiziert: {main_series} ({len(valid_data)} Bilder).")
#     print(f"Ignoriere andere Serien (z.B. { [s for s in series_counts if s != main_series] }).")

#     # --- SCHRITT 3: Gitter-Dimensionen bestimmen ---
#     unique_locs = sorted(list(set(d['loc'] for d in valid_data)))

#     # Zeitpunkte bestimmen: Pro Slice zählen wir die Bilder
#     # Da TriggerTimes leicht variieren können, sortieren wir pro Slice nach Zeit
#     # und weisen den Bildern Index 0, 1, 2... zu.
#     num_z = len(unique_locs)
#     num_t = len(valid_data) // num_z

#     print(f"Erstelle Gitter: {num_t} Zeitpunkte x {num_z} Slices.")

#     # --- SCHRITT 4: Array befüllen ---
#     h, w = valid_data[0]['pixel'].shape
#     data = np.zeros((num_t, num_z, h, w), dtype=valid_data[0]['pixel'].dtype)
#     image_ids = np.zeros((num_t, num_z))
#     image_positions = [None] * num_z

#     # Wir gruppieren die Daten nach Location
#     for z_idx, loc in enumerate(unique_locs):
#         # Alle Bilder für diese Schicht finden und nach Zeit sortieren
#         slice_images = sorted([d for d in valid_data if d['loc'] == loc], key=lambda x: x['time'])

#         # Falls eine Schicht weniger Bilder hat als andere (Lücke), nehmen wir was da ist
#         for t_idx, item in enumerate(slice_images):
#             if t_idx < num_t:
#                 data[t_idx, z_idx] = item['pixel']
#                 # ID aus Dateiname (z.B. 0459)
#                 try:
#                     fname = os.path.basename(item['file'])
#                     image_ids[t_idx, z_idx] = int(''.join(filter(str.isdigit, fname.split('-')[-1])))
#                 except:
#                     pass
#                 image_positions[z_idx] = item['pos']

#     # --- SCHRITT 5: Cleanup & Metadaten ---
#     if z_height_remove:
#         data = np.delete(data, z_height_remove, axis=1)
#         image_ids = np.delete(image_ids, z_height_remove, axis=1)
#         unique_locs = [v for i, v in enumerate(unique_locs) if i not in z_height_remove]
#         image_positions = [v for i, v in enumerate(image_positions) if i not in z_height_remove]

#     if time_frame_remove:
#         data = np.delete(data, time_frame_remove, axis=0)
#         image_ids = np.delete(image_ids, time_frame_remove, axis=0)

#     # Referenz-Metadaten vom ersten Bild der Hauptserie
#     ref_ds = pydicom.read_file(valid_data[0]['file'])
#     dicom_dir_details = {
#         'ImageOrientation': ref_ds.get('ImageOrientationPatient', [1, 0, 0, 0, 1, 0]),
#         'PixelSpacing': ref_ds.get('PixelSpacing', [1, 1]),
#         'Rows': h, 'Columns': w,
#         'SeriesNumber': main_series
#     }

#     z_sp = abs(unique_locs[1] - unique_locs[0]) if len(unique_locs) > 1 else 1.0
#     spacing = (float(z_sp), float(ref_ds.PixelSpacing[0]), float(ref_ds.PixelSpacing[1]))

#     return (data, spacing, image_ids, dicom_dir_details, unique_locs, list(range(data.shape[0])), image_positions, False, True)

def dataArrayFromDicomSingleFile(PathDicom):
    """
    Load image data from a single DICOM file.

    Parameters:
        PathDicom (str): Path to a DICOM file or a folder with one file.

    Returns:
        tuple: image data array, pixel spacing, None, metadata dictionary,
               None, None, None, is3D flag, multifile flag.
    """
    lstFilesDCM = get_sorted_dicom_filenames(PathDicom)

    # Use direct path or first file in folder
    if len(lstFilesDCM) == 0:
        f = pydicom.read_file(PathDicom)
    else:
        f = pydicom.read_file(lstFilesDCM[0])

    # Collect some header information
    dicom_dir_details = {
        'SliceLocation': f.get('SliceLocation', '?'),
        'InstanceNumber': f.get('InstanceNumber', '?'),
        'ImagePosition': f.get('ImagePositionPatient', '?'),
        'ImageOrientation': f.get('ImageOrientationPatient', '?'),
        'PatientPosition': f.get('PatientPosition', '?'),
        'PixelSpacing': f.get('PixelSpacing', '?'),
    }

    try:
        imgdata = f.pixel_array
    except:
        imgdata = np.zeros((1, 1, 1))  # Fallback for unreadable images

    # Print shape and header if valid
    if np.prod(imgdata.shape) > 1:
        print(imgdata.shape, dicom_dir_details)

    is3D = True
    multifile = False

    return imgdata[None], (0.45, 0.45, 0.45), None, dicom_dir_details, None, None, None, is3D, multifile


def dataArrayFromNifti(full_path):

    import nibabel as nib
    img = nib.load(full_path)
    hdr = img.header

    data = np.transpose(img.get_fdata(), (3,2,0,1))
    pixel_spacing = [hdr.get('pixdim')[3], hdr.get('pixdim')[1], hdr.get('pixdim')[2]]

    image_ids = None
    dicom_details = None
    slice_locations = [0 for k in range(data.shape[1])]
    # self.image_positions = [[0,0,-k*self.pixel_spacing[0]] for k in range(self.data.shape[1])]
    image_positions = [[0,0,k*pixel_spacing[0]] for k in range(data.shape[1])]
    trigger_times = None
    is3D = False
    multifile = None
    orientation = [0,1,0,1,0,0]

    return (data, pixel_spacing, image_ids, dicom_details, slice_locations, trigger_times, image_positions, is3D,multifile, orientation)










def dataArrayFromDicomFolder(PathDicom, z_height_remove=None, time_frame_remove=None, series_description=None):
    """
    Load 4D image data (time, z, y, x) from a folder of DICOM files.
 
    Parameters:
        PathDicom (str): Path to the DICOM directory.
        z_height_remove (list): Indices of slice locations to remove.
        time_frame_remove (list): Indices of time frames to remove.
        series_description (str): SeriesDescription prefix used to select a series.
 
    Returns:
        tuple: image data array, pixel spacing, image IDs, metadata dictionary,
               slice locations, trigger times, image positions, is3D flag, multifile flag.
 
        metadata['FileNames'][t, z] is the path of the DICOM file stored at
        data[t, z] (None if that cell is empty).
    """
    import pandas as pd
 
    lstFilesDCM = get_sorted_dicom_filenames(PathDicom)
 
    # ---------- Identify and select DICOM series ----------
    records = []
 
    for f in lstFilesDCM:
 
        ds = pydicom.dcmread(
            f, force=True, stop_before_pixels=True
        )
 
        uid = str(ds.get('SeriesInstanceUID', '')).strip()
 
        if not uid:
            continue
 
        desc = str(ds.get('SeriesDescription', '')).strip()
 
        # Optional filtering by SeriesDescription prefix
        if series_description is not None:
            if not desc.lower().startswith(series_description.lower()):
                continue
 
        records.append((
            ds.get('InstanceNumber', '?'),
            ds.get('SeriesNumber', '?'),
            uid,
            ds.get('SliceLocation', '?'),
            ds.get('TriggerTime', '?'),
            f,
            desc
        ))
 
    if not records:
        raise ValueError(
            f"No matching DICOM files found in {PathDicom}"
        )
 
    # Check that all selected files belong to exactly one series
    unique_uids = set(row[2] for row in records)
 
    if len(unique_uids) != 1:
        raise ValueError(
            f"Expected exactly one SeriesInstanceUID, "
            f"but found {len(unique_uids)}: {unique_uids}. "
            f"Please specify a series_description to select one series."
        )
 
    series_uid = next(iter(unique_uids))
 
    df = pd.DataFrame(
        records,
        columns=[
            'InstanceNumber', 'SeriesNumber', 'SeriesUID',
            'location', 'ttime', 'file', 'Description'
        ]
    )
 
    series_number = df['SeriesNumber'].iloc[0]
    actual_description = df['Description'].iloc[0]
 
    print(
        f"Using Series {series_number}: "
        f"'{actual_description or 'No description'}'"
    )
    print(f"SeriesInstanceUID: {series_uid}")
    print(f"Number of DICOM files: {len(df)}")
 
    # Remove temporary description column
    df = df.drop(columns=['Description'])
 
 
    df = df[df['location'] != '?'].copy()
    df = df[df['ttime'] != '?'].copy()
    df['location'] = df['location'].astype(float)
    df['ttime']    = df['ttime'].astype(float)
    df = df.sort_values(['location', 'ttime']).reset_index(drop=True)
 
    print(f"Using series {df['SeriesNumber'].iloc[0]} ('{series_description}'): {len(df)} files")
 
    # ---------- Reference file from the SAME series ----------
    RefDs = pydicom.dcmread(df['file'].iloc[0], force=True)
    _ = RefDs.PixelSpacing   # raises if missing
 
    # Assign phase index within each slice location
    df['phase'] = df.groupby('location').cumcount()
 
    n_phases        = int(df['phase'].max() + 1)
    slice_locations = sorted(df['location'].unique())
    trigger_times   = sorted(df['ttime'].unique())  # kept for return value compatibility
 
    print(f"Phases per slice:\n{df.groupby('location')['phase'].max() + 1}")
    print(f"Matrix: {n_phases} phases x {len(slice_locations)} slices")
 
    # ---------- Metadata dictionary ----------
    dicom_dir_details = {
        'SliceLocation':    RefDs.get('SliceLocation', '?'),
        'InstanceNumber':   RefDs.get('InstanceNumber', '?'),
        'ImageSize':        RefDs.pixel_array.shape,
        'ImagePosition':    RefDs.get('ImagePositionPatient', '?'),
        'ImageOrientation': RefDs.get('ImageOrientationPatient', '?'),
        'PatientPosition':  RefDs.get('PatientPosition', '?'),
        'X,Y PixelSpacing': RefDs.get('PixelSpacing', '?'),
        'Z PixelSpacing':   RefDs.get('SliceThickness', '?'),
    }
 
    # Pixel spacing (Z, Y, X)
    ConstPixelSpacing = (
        float(RefDs.SliceThickness),
        float(RefDs.PixelSpacing[0]),
        float(RefDs.PixelSpacing[1]),
    )
 
    # ---------- Allocate arrays ----------
    data            = np.zeros((n_phases, len(slice_locations), int(RefDs.Rows), int(RefDs.Columns)),
                               dtype=RefDs.pixel_array.dtype)
    placement       = np.zeros((n_phases, len(slice_locations)), dtype=int)
    image_ids       = np.zeros((n_phases, len(slice_locations)), dtype=int)
    file_names      = np.full((n_phases, len(slice_locations)), None, dtype=object)
    image_positions = [None] * len(slice_locations)
 
    loc_index = {loc: i for i, loc in enumerate(slice_locations)}
 
    # ---------- Fill ----------
    for _, row in df.iterrows():
        ds = pydicom.dcmread(row['file'], force=True)
        z = loc_index[row['location']]
        t = int(row['phase'])
        if ds.pixel_array.shape == (int(RefDs.Rows), int(RefDs.Columns)):
            data[t, z]      = ds.pixel_array
            placement[t, z] = 1
            image_ids[t, z] = int(row['InstanceNumber']) if row['InstanceNumber'] != '?' else 0
            file_names[t, z] = row['file']
            image_positions[z] = ds.get('ImagePositionPatient', '?')
 
    empty = (placement == 0).sum()
    print(f"Empty cells after loading: {empty} / {placement.size}")
 
    # ---------- Optional: remove z heights and time frames ----------
    if z_height_remove:
        data            = np.delete(data, z_height_remove, axis=1)
        image_ids       = np.delete(image_ids, z_height_remove, axis=1)
        file_names      = np.delete(file_names, z_height_remove, axis=1)
        image_positions = [p for i, p in enumerate(image_positions) if i not in z_height_remove]
        slice_locations = [s for i, s in enumerate(slice_locations) if i not in z_height_remove]
 
    if time_frame_remove:
        data       = np.delete(data, time_frame_remove, axis=0)
        image_ids  = np.delete(image_ids, time_frame_remove, axis=0)
        file_names = np.delete(file_names, time_frame_remove, axis=0)
 
    dicom_dir_details['FileNames'] = file_names

    # print(file_names)

    # print(data.shape)
    # print(file_names.shape)

    # import matplotlib.pyplot as plt
    # plt.imshow(data[0, 10])
    # plt.savefig('output.png')

    # print(file_names[0, 10])
    # sys.exit()
 
    is3D      = False
    multifile = True
 
    # 1) Left-right flip (flip along W, the last axis)
    # data = np.flip(data, axis=3).copy()
 
    # # 2) Up-down flip (flip along H, the second-to-last axis)
    # data = np.flip(data, axis=2).copy()
 
    # # 3) Both (flip along H and W, equals a 180° rotation)
    # data = np.flip(data, axis=(2, 3)).copy()
 
 
    return data, ConstPixelSpacing, image_ids, dicom_dir_details, slice_locations, trigger_times, image_positions, is3D, multifile



def load_multi_folder_sax(sax_folders, z_height_remove=None, time_frame_remove=None):
    """
    Load a SAX series split across multiple folders (one z-slice per folder)
    and combine them into the standard (time, z, y, x) format.
 
    Parameters:
        sax_folders (list of str): Ordered list of folder paths, one per z-slice.
                                   Should be sorted in the correct z order (apex to base or vice versa).
    Returns:
        Same tuple as dataArrayFromDicomFolder.
        metadata['FileNames'][t, z] is the path of the DICOM file stored at data[t, z].
    """
    all_data, all_ids, all_names = [], [], []
    all_positions, all_locations = [], []
 
    for folder in sax_folders:
        data, ConstPixelSpacing, image_ids, dicom_dir_details, slice_locations, trigger_times, image_positions, is3D, multifile = \
            dataArrayFromDicomFolder(folder)
        # data shape: (time, 1, y, x)
        all_data.append(data)
        all_ids.append(image_ids)
        all_names.append(dicom_dir_details['FileNames'])
        all_positions.append(image_positions[0])
        all_locations.append(slice_locations[0])
 
    # Stack along z axis -> (time, z, y, x); IDs and names -> (time, z)
    combined_data = np.concatenate(all_data, axis=1)
    combined_ids = np.concatenate(all_ids, axis=1)
    combined_names = np.concatenate(all_names, axis=1)
 
    combined_image_positions = all_positions
    combined_slice_locations = all_locations
 
    if z_height_remove:
        combined_data = np.delete(combined_data, z_height_remove, axis=1)
        combined_ids = np.delete(combined_ids, z_height_remove, axis=1)
        combined_names = np.delete(combined_names, z_height_remove, axis=1)
        combined_image_positions = [item for i, item in enumerate(combined_image_positions) if i not in z_height_remove]
        combined_slice_locations = [item for i, item in enumerate(combined_slice_locations) if i not in z_height_remove]
 
    if time_frame_remove:
        combined_data = np.delete(combined_data, time_frame_remove, axis=0)
        combined_ids = np.delete(combined_ids, time_frame_remove, axis=0)
        combined_names = np.delete(combined_names, time_frame_remove, axis=0)
 
    dicom_dir_details['FileNames'] = combined_names

    print(combined_data.shape)
    print(combined_names.shape)

    import matplotlib.pyplot as plt

    plt.imshow(combined_data[0, 12], cmap='gray')
    plt.savefig('output.png')

    print(combined_names[0, 12])
    sys.exit()
 
    return combined_data, ConstPixelSpacing, combined_ids, dicom_dir_details, combined_slice_locations, trigger_times, combined_image_positions, is3D, multifile