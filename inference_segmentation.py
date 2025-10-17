import os
import logging
import argparse
import glob
import collections
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchio as tio
from torchvision.transforms import Resize, InterpolationMode
import nibabel as nib
from munch import Munch
import scipy
import scipy.ndimage as ndi
import skimage
from skimage.morphology import convex_hull_image
from tqdm import tqdm
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from utils import *


device = get_device()


def fast_load(nii):
    """Quickly load array from nifti file"""
    return np.asarray(nib.load(nii).dataobj).squeeze()


def save_nifti(arr, ref_nib, out_path, dtype=None):
    header = ref_nib.header.copy()
    header.set_data_dtype(dtype if dtype is not None else arr.dtype)
    out_nib = nib.Nifti1Image(arr, ref_nib.affine, header)
    nib.save(out_nib, out_path)


def calc_prediction_metrics(y_pred):
    """Calculate metrics on predicted segmentation mask"""
    # Calculate basic statistics about the prediction
    total_voxels = y_pred.size
    foreground_voxels = np.sum(y_pred > 0)
    foreground_fraction = foreground_voxels / total_voxels

    # Count connected components
    try:
        from scipy import ndimage

        labeled_array, num_features = ndimage.label(y_pred > 0)
        num_components = num_features
    except:
        num_components = None

    metrics = {
        "total_voxels": int(total_voxels),
        "foreground_voxels": int(foreground_voxels),
        "foreground_fraction": float(foreground_fraction),
        "num_connected_components": num_components,
    }
    return metrics


def transform_batch(arr_nchwd, transform):
    # apply torchio transforms to a batch of CHWD images
    return np.stack([transform(x) for x in arr_nchwd])


def simple_normalize(arr):
    """Simple min-max normalization to [0, 1]"""
    arr = arr.astype(float)
    arr_min = arr.min()
    arr_max = arr.max()
    if arr_max > arr_min:
        return (arr - arr_min) / (arr_max - arr_min)
    else:
        return arr


def infer_ed_es_frames_3d(binary_mask_hwdt, sparse=False):
    fg_volumes_by_frame = binary_mask_hwdt.sum(axis=(0, 1, 2))
    if sparse:
        # in GT case, only two frames should be labeled
        ann_frames = np.where(fg_volumes_by_frame > 0)[0]
        assert len(ann_frames) == 2
        # assign to ED/ES
        if fg_volumes_by_frame[ann_frames[0]] < fg_volumes_by_frame[ann_frames[1]]:
            es_frame, ed_frame = ann_frames
        else:
            ed_frame, es_frame = ann_frames
    else:
        # in pred case, every frame is labeled
        ed_frame = np.argmax(fg_volumes_by_frame)
        es_frame = np.argmin(fg_volumes_by_frame)
    return ed_frame, es_frame


def infer_ed_es_frames_2d(binary_mask_hwt, sparse=False):
    fg_volumes_by_frame = binary_mask_hwt.sum(axis=(0, 1))
    if sparse:
        # in GT case, only two frames should be labeled
        ann_frames = np.where(fg_volumes_by_frame > 0)[0]
        assert len(ann_frames) == 2
        # assign to ED/ES
        if fg_volumes_by_frame[ann_frames[0]] < fg_volumes_by_frame[ann_frames[1]]:
            es_frame, ed_frame = ann_frames
        else:
            ed_frame, es_frame = ann_frames
    else:
        # in pred case, every frame is labeled
        ed_frame = np.argmax(fg_volumes_by_frame)
        es_frame = np.argmin(fg_volumes_by_frame)
    return ed_frame, es_frame


def infer_single_image_3d(img_hwdt: np.ndarray, model: torch.nn.Module, configs: Munch):
    model_input = np.transpose(img_hwdt, (3, 0, 1, 2))  # NHWD (treat time as batch dim)
    model_input = np.expand_dims(model_input, axis=1)  # NCHWD

    # ensure input shape is compatible with model
    num_pools = model.n_blocks - 1
    model_shape_multiple = [2**num_pools for _ in range(3)]
    fix_shape = tio.EnsureShapeMultiple(model_shape_multiple)
    model_input = transform_batch(model_input, fix_shape)

    # apply normalization
    # Always use simple min-max normalization
    model_input = np.stack([simple_normalize(x) for x in model_input])

    model_input = np.transpose(
        model_input, (0, 1, 4, 2, 3)
    )  # NCDHW (for model compatibility)
    model_input = (
        torch.from_numpy(model_input).to(device, dtype=torch.float).contiguous()
    )  # NCDHW, torch

    # Run inference with MC dropout
    # with torch.no_grad():
    #    model_output = model(model_input) # Should return NC2DHW or NCDHW logits
    x_samples = []
    for _ in range(configs.num_forward_passes):
        with torch.no_grad():
            x_out = model(model_input)  # [B2DHW] * C
            x_out = [F.softmax(x, dim=1) for x in x_out]
        x_out = torch.stack(x_out, dim=0)  # CB2DHW
        x_out = torch.permute(x_out, (1, 0, 2, 3, 4, 5))  # BC2DHW
        x_samples.append(x_out)
    x_samples = torch.stack(
        x_samples, dim=0
    )  # [num_forward_passes, bsz, num_classes, 2, D, H, W]
    # calculate mean
    x_mean = torch.mean(x_samples, dim=0)  # BC2DHW
    model_output = x_mean.cpu().numpy()  # BC2DHW

    # flatten across classes, assigning voxels to classes with tie-breaks:
    # 1. if all foreground classes have binary probability < 0.5, assign background
    # 2. otherwise, assign foreground class with highest probability
    model_output = F.softmax(
        torch.from_numpy(model_output), dim=2
    ).numpy()  # NC2DHW probs
    model_output = model_output[:, :, 1, :, :, :]  # get foreground probs (NCDHW)
    model_output = np.pad(
        model_output,
        ((0, 0), (1, 0), (0, 0), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0.5,
    )  # prepend 0.5 as the background prob
    model_output = model_output.argmax(axis=1)  # NDHW class indices

    # transpose to HWD + revert to orig shape
    model_output = np.transpose(model_output, (0, 2, 3, 1))  # NHWD
    model_output = np.expand_dims(model_output, axis=1)  # NCHWD
    revert_shape = tio.CropOrPad(img_hwdt.shape[:3])
    model_output = transform_batch(model_output, revert_shape)
    model_output = model_output[:, 0, :, :, :]

    # revert batch -> time axis
    model_output = np.transpose(model_output, (1, 2, 3, 0))  # HWDT
    model_output = model_output.astype(np.uint8)

    return model_output


def infer_single_image_2d(img_hwt: np.ndarray, model: torch.nn.Module, configs: Munch):
    model_input = np.transpose(img_hwt, (2, 0, 1))  # NHW (treat time as batch dim)
    model_input = np.expand_dims(model_input, axis=1)  # NCHW

    # normalize
    model_input = np.stack([simple_normalize(x[0]) for x in model_input])
    model_input = np.expand_dims(model_input, axis=1)  # Add channel dim back
    model_input = torch.from_numpy(model_input)

    # reshape to model input shape if specified
    original_size = model_input.shape[2:4]
    target_size = configs.inp_size[1:3]
    model_input = Resize(target_size, interpolation=InterpolationMode.BILINEAR)(
        model_input
    )

    model_input = model_input.to(device, dtype=torch.float).contiguous()  # NCHW, torch

    with torch.no_grad():
        model_output = model(model_input)  # list of N2HW per class

    model_output = torch.stack(model_output, dim=1).to("cpu")  # NC2HW logits

    # flatten across classes, assigning voxels to classes with tie-breaks:
    # 1. if all foreground classes have binary probability < 0.5, assign background
    # 2. otherwise, assign foreground class with highest probability
    model_output = F.softmax(model_output, dim=2).numpy()  # NC2HW probs
    model_output = model_output[:, :, 1, :, :]  # get foreground probs (NCHW)
    model_output = np.pad(
        model_output,
        ((0, 0), (1, 0), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0.5,
    )  # prepend 0.5 as the background prob
    model_output = model_output.argmax(axis=1)  # NHW class indices

    # revert to orig shape
    model_output = Resize(original_size, interpolation=InterpolationMode.NEAREST)(
        torch.from_numpy(model_output)
    ).numpy()

    # revert batch -> time axis
    model_output = np.transpose(model_output, (1, 2, 0))  # HWT
    model_output = model_output.astype(np.uint8)
    return model_output


def mask2contour_3d(mask_hwdt):
    # quickly convert a mask to contours
    xM = scipy.ndimage.maximum_filter(mask_hwdt, size=[3, 3, 1, 1], mode="reflect")
    xm = scipy.ndimage.minimum_filter(mask_hwdt, size=[3, 3, 1, 1], mode="reflect")
    xborder = np.not_equal(xM, xm) * mask_hwdt
    return xborder


def mask2contour_2d(mask_hwt):
    # quickly convert a mask to contours
    xM = scipy.ndimage.maximum_filter(mask_hwt, size=[3, 3, 1], mode="reflect")
    xm = scipy.ndimage.minimum_filter(mask_hwt, size=[3, 3, 1], mode="reflect")
    xborder = np.not_equal(xM, xm) * mask_hwt
    return xborder


def calc_wall_thickness(
    img_hwzt, inner_mask_hwzt, outer_mask_hwzt, spatial_res, plot_file=None
):
    """Calculate wall thickness metrics for 3D cardiac images"""
    # drop un-annotated timepoints
    t_slices = np.where(inner_mask_hwzt.sum(axis=(0, 1, 2)) > 0)[0]
    img_hwzt = img_hwzt[:, :, :, t_slices]
    inner_mask_hwzt = inner_mask_hwzt[:, :, :, t_slices]
    outer_mask_hwzt = outer_mask_hwzt[:, :, :, t_slices]
    # find systole and diastole
    inner_voxels_t = inner_mask_hwzt.sum(axis=(0, 1, 2))
    diastole_t = np.argmax(inner_voxels_t)
    systole_t = np.argmin(inner_voxels_t)
    outer_systole_mask_hwz = outer_mask_hwzt[:, :, :, systole_t]
    inner_systole_mask_hwz = inner_mask_hwzt[:, :, :, systole_t]
    outer_diastole_mask_hwz = outer_mask_hwzt[:, :, :, diastole_t]
    inner_diastole_mask_hwz = inner_mask_hwzt[:, :, :, diastole_t]
    # remove papillary muscles from myocardial wall segmentation
    # taking convex hull of the blood pool works decently
    inner_systole_mask_hwz = convex_hull_image(inner_systole_mask_hwz)
    inner_diastole_mask_hwz = convex_hull_image(inner_diastole_mask_hwz)
    outer_systole_mask_hwz *= np.logical_not(inner_systole_mask_hwz)
    outer_diastole_mask_hwz *= np.logical_not(inner_diastole_mask_hwz)
    # filter z-slices based on presence of blood pool at systole
    outer_z_slices = np.where(outer_systole_mask_hwz.sum(axis=(0, 1)) > 0)[0]
    inner_z_slices = np.where(inner_systole_mask_hwz.sum(axis=(0, 1)) > 0)[0]
    all_z_slices = list(inner_z_slices)
    # define segments in terms of z-slices and angles. the segments are spread across 4 strata;
    # the inner z-slices should be equally partitioned into the first 3 strata, then the apex slice
    # (if present) is assigned to the last stratum
    stratum_assignment = np.floor(
        np.linspace(0, 3, len(all_z_slices), endpoint=False)
    ).astype(int)
    segments_per_stratum = np.array([6, 6, 4])
    offsets_per_stratum = np.array([-120, -120, -135])
    apex_slice = outer_z_slices.max()
    if apex_slice > all_z_slices[-1]:
        all_z_slices.append(apex_slice)
        stratum_assignment = np.concatenate([stratum_assignment, [3]])
        segments_per_stratum = np.concatenate([segments_per_stratum, [1]])
        offsets_per_stratum = np.concatenate([offsets_per_stratum, [0]])
    # calculate cross-sections for each z-slice and angle
    diastole_segment_thickness = collections.defaultdict(list)
    systole_segment_thickness = collections.defaultdict(list)
    if plot_file:
        fig, ax = plt.subplots(
            4, len(all_z_slices), figsize=(4 * len(all_z_slices), 16)
        )
        if len(all_z_slices) == 1:
            ax = ax.reshape(4, 1)
        ax[0][0].set_ylabel("Diastole")
        ax[1][0].set_ylabel("DiastolePolar")
        ax[2][0].set_ylabel("Systole")
        ax[3][0].set_ylabel("SystolePolar")
    reference_angle = None
    m, n = outer_diastole_mask_hwz.shape[0:2]
    y_grid, x_grid = np.ogrid[0:m, 0:n]
    # determine center of mass and max radius
    y_ctr, x_ctr, _ = ndi.center_of_mass(
        outer_systole_mask_hwz
    )  # use outer mask, over all slices
    y_ctr, x_ctr = int(round(y_ctr)), int(round(x_ctr))
    dist_grid = np.sqrt((y_grid - y_ctr) ** 2 + (x_grid - x_ctr) ** 2)
    max_radius = (
        int(dist_grid[np.where(outer_diastole_mask_hwz.sum(axis=2) > 0)].max()) * 2
    )
    for i, z_idx in enumerate(all_z_slices):
        # extract slices
        diastole_img_hw = img_hwzt[:, :, z_idx, diastole_t].astype(float)
        diastole_mask_hw = outer_diastole_mask_hwz[:, :, z_idx].astype(float)
        systole_img_hw = img_hwzt[:, :, z_idx, systole_t].astype(float)
        systole_mask_hw = outer_systole_mask_hwz[:, :, z_idx].astype(float)
        # convert to polar coords (angle x radius)
        diastole_img_ar = cv2.linearPolar(
            diastole_img_hw, (x_ctr, y_ctr), max_radius, cv2.WARP_FILL_OUTLIERS
        )
        diastole_mask_ar = cv2.linearPolar(
            diastole_mask_hw, (x_ctr, y_ctr), max_radius, cv2.WARP_FILL_OUTLIERS
        )
        systole_img_ar = cv2.linearPolar(
            systole_img_hw, (x_ctr, y_ctr), max_radius, cv2.WARP_FILL_OUTLIERS
        )
        systole_mask_ar = cv2.linearPolar(
            systole_mask_hw, (x_ctr, y_ctr), max_radius, cv2.WARP_FILL_OUTLIERS
        )
        num_angles, num_radii = (
            diastole_mask_ar.shape
        )  # number of discrete angles and radial points in projection
        # filter broken masks
        valid_slice = True
        diastole_min_thickness = np.sum(diastole_mask_ar, axis=1).min()
        systole_min_thickness = np.sum(systole_mask_ar, axis=1).min()
        if diastole_min_thickness == 0 or systole_min_thickness == 0:
            valid_slice = False
        if valid_slice and reference_angle is None:
            # find angle of "maximal brightness" corresponding to middle of right ventricle
            myo_border_radius = np.where(diastole_mask_ar.sum(axis=0) > 0)[0].max()
            reference_angle = (
                np.argmax(np.median(diastole_img_ar[:, myo_border_radius:], axis=1))
                * 360
                / num_angles
            )
        # determine offsets
        stratum_idx = stratum_assignment[i]
        num_segments = segments_per_stratum[stratum_idx]
        offset_degrees = offsets_per_stratum[stratum_idx] + (reference_angle or 0)
        offset_idx = int(round(offset_degrees * num_angles / 360))
        # crop images, shift polar projections to beginning of first segment
        diastole_img_hw_crop = diastole_img_hw[
            y_ctr - max_radius : y_ctr + max_radius,
            x_ctr - max_radius : x_ctr + max_radius + 1,
        ]
        diastole_mask_hw_crop = diastole_mask_hw[
            y_ctr - max_radius : y_ctr + max_radius,
            x_ctr - max_radius : x_ctr + max_radius + 1,
        ]
        systole_img_hw_crop = systole_img_hw[
            y_ctr - max_radius : y_ctr + max_radius,
            x_ctr - max_radius : x_ctr + max_radius + 1,
        ]
        systole_mask_hw_crop = systole_mask_hw[
            y_ctr - max_radius : y_ctr + max_radius,
            x_ctr - max_radius : x_ctr + max_radius + 1,
        ]
        diastole_img_ar_roll = np.roll(diastole_img_ar, -offset_idx, axis=0)
        diastole_mask_ar_roll = np.roll(diastole_mask_ar, -offset_idx, axis=0)
        systole_img_ar_roll = np.roll(systole_img_ar, -offset_idx, axis=0)
        systole_mask_ar_roll = np.roll(systole_mask_ar, -offset_idx, axis=0)
        # calculate angular thickness (correcting for re-scaling of pixels in the projection)
        diastole_angular_thickness = (
            np.sum(diastole_mask_ar_roll, axis=1) * spatial_res * max_radius / num_radii
        )
        systole_angular_thickness = (
            np.sum(systole_mask_ar_roll, axis=1) * spatial_res * max_radius / num_radii
        )
        # visualize
        if plot_file:
            ax[0][i].set_title("z = {}".format(z_idx))
            ax[0][i].imshow(diastole_img_hw_crop, cmap="Greys_r")
            ax[0][i].imshow(
                np.ma.masked_where(diastole_mask_hw_crop < 0.5, diastole_mask_hw_crop),
                cmap="Greys",
            )
            ax[0][i].set_xticks([])
            ax[0][i].set_yticks([])
            ax[1][i].imshow(diastole_img_ar_roll, cmap="Greys_r")
            ax[1][i].imshow(
                np.ma.masked_where(diastole_mask_ar_roll < 0.5, diastole_mask_ar_roll),
                cmap="Greys",
            )
            ax[1][i].set_xticks([])
            ax[1][i].set_yticks([])
            ax[2][i].imshow(systole_img_hw_crop, cmap="Greys_r")
            ax[2][i].imshow(
                np.ma.masked_where(systole_mask_hw_crop < 0.5, systole_mask_hw_crop),
                cmap="Greys",
            )
            ax[2][i].set_xticks([])
            ax[2][i].set_yticks([])
            ax[3][i].imshow(systole_img_ar_roll, cmap="Greys_r")
            ax[3][i].imshow(
                np.ma.masked_where(systole_mask_ar_roll < 0.5, systole_mask_ar_roll),
                cmap="Greys",
            )
            ax[3][i].set_xticks([])
            ax[3][i].set_yticks([])
            # setup polar axes(invert theta so angles increase clockwise)
            diastole_polar_ax = fig.add_axes(
                ax[0][i].get_position(), frameon=False, projection="polar"
            )
            diastole_polar_ax.set_xticklabels([])
            diastole_polar_ax.set_yticklabels([])
            diastole_polar_ax.set_theta_direction(-1)
            systole_polar_ax = fig.add_axes(
                ax[2][i].get_position(), frameon=False, projection="polar"
            )
            systole_polar_ax.set_xticklabels([])
            systole_polar_ax.set_yticklabels([])
            systole_polar_ax.set_theta_direction(-1)
        if not valid_slice:
            continue
        for j in range(num_segments):
            # calculate mean thickness per-segment
            segment_idx = segments_per_stratum[:stratum_idx].sum() + j + 1
            min_angle_idx = int(round(j * num_angles / num_segments))
            max_angle_idx = int(round((j + 1) * num_angles / num_segments))
            diastole_mean_thickness = diastole_angular_thickness[
                min_angle_idx:max_angle_idx
            ].mean()
            systole_mean_thickness = systole_angular_thickness[
                min_angle_idx:max_angle_idx
            ].mean()
            diastole_segment_thickness[segment_idx].append(diastole_mean_thickness)
            systole_segment_thickness[segment_idx].append(systole_mean_thickness)
            # overlay segments on plot
            if plot_file:
                patch_color = diastole_polar_ax._get_lines.get_next_color()
                draw_angle = np.deg2rad((j * 360 / num_segments) + offset_degrees)
                for axis in [diastole_polar_ax, systole_polar_ax]:
                    axis.add_patch(
                        patches.Rectangle(
                            (draw_angle, 0),
                            np.deg2rad(360 / num_segments),
                            max_radius,
                            linewidth=1,
                            label=segment_idx,
                            facecolor=patch_color,
                            alpha=0.4,
                        )
                    )
                for axis in [ax[1][i], ax[3][i]]:
                    axis.add_patch(
                        patches.Rectangle(
                            (0, min_angle_idx),
                            num_radii,
                            max_angle_idx - min_angle_idx,
                            linewidth=1,
                            label=segment_idx,
                            facecolor=patch_color,
                            alpha=0.4,
                        )
                    )
        if plot_file:
            ax[1][i].legend(title="Segment")
            ax[3][i].legend(title="Segment")
    thickness_stats = {}
    for segment_num, thickness_vals in diastole_segment_thickness.items():
        thickness_stats["wED{}".format(segment_num)] = np.mean(thickness_vals)
    for segment_num, thickness_vals in systole_segment_thickness.items():
        thickness_stats["wES{}".format(segment_num)] = np.mean(thickness_vals)
    if plot_file:
        plt.savefig(plot_file, dpi=100)
        plt.close()
    return thickness_stats


def run_inference_3d(
    configs: Munch, datasets: List[Dict], out_dir: str, model
) -> List[Dict]:
    """Run 3D segmentation inference"""
    nifti_out_dir = os.path.join(out_dir, "masks")
    visual_out_dir = os.path.join(out_dir, "visualizations")
    os.makedirs(visual_out_dir, exist_ok=True)
    os.makedirs(nifti_out_dir, exist_ok=True)

    list_meta_dict = []
    for dataset in tqdm(datasets):
        image_file = dataset["filename"]
        px_nii_name = os.path.split(image_file)[1]  # basename for outputs

        img_hwdt = fast_load(image_file)

        # load nibabel object (needed for header access)
        pixel_nifti_loaded = nib.load(image_file)

        # infer all timeframes
        mask_hwdt_pred = infer_single_image_3d(img_hwdt, model, configs)
        seg_classes_pred = {"blood": 1, "myocardium": 2, "RV_blood": 3}

        # predicted volume metrics for downstream analysis
        ed_frame, es_frame = infer_ed_es_frames_3d(
            mask_hwdt_pred == seg_classes_pred["blood"]
        )
        frame_indexes_pred = {"ED": ed_frame, "ES": es_frame}
        dataset["index_ED"] = int(frame_indexes_pred["ED"])
        dataset["index_ES"] = int(frame_indexes_pred["ES"])
        voxel_size = np.prod(pixel_nifti_loaded.header["pixdim"][1:4])  # mm3

        # derived cardiac params
        myocardial_density = 1.04  # g/ml
        dataset["LVEDV"] = float(
            voxel_size
            * np.sum(
                mask_hwdt_pred[:, :, :, dataset["index_ED"]]
                == seg_classes_pred["blood"]
            )
        )  # end diastolic volume
        dataset["LVESV"] = float(
            voxel_size
            * np.sum(
                mask_hwdt_pred[:, :, :, dataset["index_ES"]]
                == seg_classes_pred["blood"]
            )
        )  # end systolic volume
        dataset["LVSV"] = dataset["LVEDV"] - dataset["LVESV"]  # stroke volume
        dataset["LVEF"] = (
            dataset["LVSV"] / dataset["LVEDV"] if dataset["LVEDV"] > 0 else np.nan
        )  # ejection fraction
        dataset["LVM"] = float(
            voxel_size
            * np.sum(
                mask_hwdt_pred[:, :, :, dataset["index_ED"]]
                == seg_classes_pred["myocardium"]
            )
            * myocardial_density
        )  # left ventricular mass

        dataset["RVEDV"] = float(
            voxel_size
            * np.sum(
                mask_hwdt_pred[:, :, :, dataset["index_ED"]]
                == seg_classes_pred["RV_blood"]
            )
        )  # end diastolic volume
        dataset["RVESV"] = float(
            voxel_size
            * np.sum(
                mask_hwdt_pred[:, :, :, dataset["index_ES"]]
                == seg_classes_pred["RV_blood"]
            )
        )  # end systolic volume
        dataset["RVSV"] = dataset["RVEDV"] - dataset["RVESV"]  # stroke volume
        dataset["RVEF"] = (
            dataset["RVSV"] / dataset["RVEDV"] if dataset["RVEDV"] > 0 else np.nan
        )  # ejection fraction

        # save mask
        curr_out_masks_nifti = os.path.join(nifti_out_dir, "{}".format(px_nii_name))
        save_nifti(
            mask_hwdt_pred,
            pixel_nifti_loaded,
            curr_out_masks_nifti,
            dtype=np.uint16,  # uint16 is needed for compatibility with UI software (ITK-Snap)
        )

        # Calculate wall thickness metrics for 3D mode
        try:
            # Load the original image for wall thickness calculation
            xyz_res = pixel_nifti_loaded.header["pixdim"][1:4].tolist()
            spatial_res = xyz_res[0]  # assuming X and Y resolutions are equal

            # Prepare masks for wall thickness calculation
            thickness_inner_mask_hwzt = mask_hwdt_pred == seg_classes_pred["blood"]
            thickness_outer_mask_hwzt = mask_hwdt_pred == seg_classes_pred["myocardium"]

            # Calculate wall thickness
            plot_file = os.path.join(
                visual_out_dir,
                px_nii_name.replace(".nii", "_wall_thickness.png").replace(".gz", ""),
            )
            thickness_stats = calc_wall_thickness(
                img_hwdt,
                thickness_inner_mask_hwzt,
                thickness_outer_mask_hwzt,
                spatial_res,
                plot_file=plot_file,
            )

            # Add thickness stats to dataset
            dataset.update(thickness_stats)

        except Exception as e:
            logging.warning(f"Failed to measure thickness for {image_file}. Error: {e}")

        # animated visualization
        curr_video = os.path.join(
            visual_out_dir, px_nii_name.replace(".nii", "_video.mp4")
        )
        # colorize image + mask (NOTE: cv2 colors are BGR, not RGB)
        vis_img_hwdt = img_hwdt
        # enhance visual contrast
        visual_contrast_pct = 0.5
        vmin, vmax = np.percentile(
            vis_img_hwdt, (visual_contrast_pct, 100 - visual_contrast_pct)
        )
        eps = 1e-3  # for numerical stability, due to bugs in skimage float rounding
        vis_img_hwdt = skimage.exposure.rescale_intensity(
            vis_img_hwdt, in_range=(vmin, vmax), out_range=(eps, 1 - eps)
        )
        vis_img_hwdt = skimage.img_as_ubyte(vis_img_hwdt)
        vis_img_hwdtc = skimage.color.gray2rgb(vis_img_hwdt)
        class_labels = mask2contour_3d(mask_hwdt_pred)
        class_colors = np.array(
            [[0, 0, 0], [0, 0, 255], [0, 255, 0], [255, 0, 0]], dtype=np.uint8
        )
        vis_mask_hwdtc = np.take(class_colors, class_labels, axis=0)
        vis_mask_hwdtc = skimage.img_as_ubyte(vis_mask_hwdtc)
        vis_blend_hwdtc = cv2.addWeighted(vis_img_hwdtc, 0.5, vis_mask_hwdtc, 1.0, 0.0)

        # save as tiled video
        fps = 4
        fmt = "mjpg"  # NOTE: setting this to 'mp4v' produces corrupted videos. this needs to be set to 'mjpg' even though it produces a warning.
        fourcc = cv2.VideoWriter_fourcc(*fmt)
        nrows = 4
        ncols = 4
        H, W, D, T, _ = vis_blend_hwdtc.shape
        video_writer = cv2.VideoWriter(curr_video, fourcc, fps, (W * ncols, H * nrows))

        def tile_image(img):
            H, W, D, C = img.shape
            # helper func to tile image along D
            # see https://stackoverflow.com/questions/65467978/how-do-i-concatenate-up-to-4-images-in-a-grid-with-python
            img = np.transpose(img, (2, 0, 1, 3))  # DHWC
            img = np.concatenate(
                [img, np.zeros((nrows * ncols - D, H, W, C), dtype=img.dtype)]
            )  # padding
            img = img.reshape((ncols, nrows, H, W, C), order="F")  # note the order
            img = np.concatenate(img, axis=2)  # rows, H, W, C
            img = np.concatenate(img, axis=0)  # H, W, C
            return img

        for t in range(T):
            frame = vis_blend_hwdtc[:, :, :, t, :]  # HWDC
            frame = tile_image(frame)  # HWC
            video_writer.write(frame)
        video_writer.release()

        list_meta_dict.append(dataset)

    return list_meta_dict


def run_inference_2d(
    configs: Munch, datasets: List[Dict], out_dir: str, model
) -> List[Dict]:
    """Run 2D segmentation inference"""
    nifti_out_dir = os.path.join(out_dir, "masks")
    visual_out_dir = os.path.join(out_dir, "visualizations")
    os.makedirs(visual_out_dir, exist_ok=True)
    os.makedirs(nifti_out_dir, exist_ok=True)

    list_meta_dict = []
    for dataset in tqdm(datasets):
        image_file = dataset["filename"]
        img_hwt = fast_load(image_file)
        px_nii_name = os.path.split(image_file)[1]

        # load nibabel object (needed for header access)
        pixel_nifti_loaded = nib.load(image_file)

        # infer all timeframes
        mask_hwt_pred = infer_single_image_2d(img_hwt, model, configs)

        # Determine segmentation classes based on config
        if configs.model_parameters.out_classes == 3:
            seg_classes_pred = {"LV myocardium": 1, "LV blood": 2, "LA blood": 3}
        elif configs.model_parameters.out_classes == 4:
            seg_classes_pred = {
                "LV myocardium": 1,
                "LV blood": 2,
                "LA blood": 3,
                "RV blood": 4,
            }
        else:
            raise ValueError("configs.model_parameters.out_classes must be 3 or 4")

        ed_frame, es_frame = infer_ed_es_frames_2d(
            mask_hwt_pred == seg_classes_pred["LV blood"]
        )

        frame_indexes_pred = {"ED": ed_frame, "ES": es_frame}
        dataset["index_ED"] = int(frame_indexes_pred["ED"])
        dataset["index_ES"] = int(frame_indexes_pred["ES"])
        voxel_size = np.prod(pixel_nifti_loaded.header["pixdim"][1:3])  # mm2

        # compute LAmin, LAmax separately if LA blood is present
        la_blood_key = next((k for k in seg_classes_pred if "LA blood" in k), None)
        if la_blood_key:
            la_area_by_frame = (mask_hwt_pred == seg_classes_pred[la_blood_key]).sum(
                axis=(0, 1)
            )
            la_max_area = la_area_by_frame.max() * voxel_size
            la_min_area = la_area_by_frame.min() * voxel_size
            dataset["LA_max"] = float(la_max_area)
            dataset["LA_min"] = float(la_min_area)

        # save mask
        curr_out_masks_nifti = os.path.join(nifti_out_dir, "{}".format(px_nii_name))
        save_nifti(
            mask_hwt_pred,
            pixel_nifti_loaded,
            curr_out_masks_nifti,
            dtype=np.uint16,  # uint16 is needed for compatibility with UI software (ITK-Snap)
        )

        # save video
        curr_video = os.path.join(
            visual_out_dir, px_nii_name.replace(".nii", "_video.mp4")
        )

        # animated visualization
        # colorize image + mask (NOTE: cv2 colors are BGR, not RGB)
        vis_img_hwt = img_hwt
        # enhance visual contrast
        visual_contrast_pct = 0.5
        vmin, vmax = np.percentile(
            vis_img_hwt, (visual_contrast_pct, 100 - visual_contrast_pct)
        )
        eps = 1e-3  # for numerical stability, due to bugs in skimage float rounding
        vis_img_hwt = skimage.exposure.rescale_intensity(
            vis_img_hwt, in_range=(vmin, vmax), out_range=(eps, 1 - eps)
        )
        vis_img_hwt = skimage.img_as_ubyte(vis_img_hwt)
        vis_img_hwtc = skimage.color.gray2rgb(vis_img_hwt)
        class_labels = mask2contour_2d(mask_hwt_pred)
        class_colors = np.array(
            [[0, 0, 0], [0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 255, 255]],
            dtype=np.uint8,
        )
        vis_mask_hwtc = np.take(class_colors, class_labels, axis=0)
        vis_mask_hwtc = skimage.img_as_ubyte(vis_mask_hwtc)
        vis_blend_hwtc = cv2.addWeighted(vis_img_hwtc, 0.5, vis_mask_hwtc, 1.0, 0.0)

        # save as tiled video
        fps = 4
        fmt = "mjpg"  # NOTE: setting this to 'mp4v' produces corrupted videos. this needs to be set to 'mjpg' even though it produces a warning.
        fourcc = cv2.VideoWriter_fourcc(*fmt)
        H, W, T, _ = vis_blend_hwtc.shape
        video_writer = cv2.VideoWriter(curr_video, fourcc, fps, (W, H))
        for t in range(T):
            frame = vis_blend_hwtc[:, :, t, :]  # HWC
            video_writer.write(frame)
        video_writer.release()

        list_meta_dict.append(dataset)

    return list_meta_dict


def run_inference(input_dir: str, output_dir: str, config_name: str) -> None:
    """
    Entrypoint to execution of the script. Runs inference of segmentation model on NIFTI files in input directory.
    Supports both 2D and 3D segmentation based on the config file.
    Args:
        input_dir: directory containing NIFTI files
        output_dir: directory for output files
        config_name: name of config file (short_axis, long_axis_2ch, or long_axis_4ch)
    """
    # Load config from file
    config_file = os.path.join(
        os.path.dirname(__file__), "configs", f"{config_name}.yml"
    )
    if not os.path.exists(config_file):
        raise ValueError(f"Config file not found: {config_file}")

    configs = parse_config_file(config_file)
    configs = Munch(configs)

    # Map model_type to model_architecture
    model_type_mapping = {"unet_3D": "unet3d.UNet3D", "unet_2D": "unet2d.UNet2D"}

    if configs.model_type not in model_type_mapping:
        raise ValueError(f"Unknown model_type: {configs.model_type}")

    model_architecture = model_type_mapping[configs.model_type]

    # Make checkpoint path absolute if it's relative
    checkpoint_file = configs.checkpoint_file
    if not os.path.isabs(checkpoint_file):
        checkpoint_file = os.path.join(os.path.dirname(__file__), checkpoint_file)

    if configs.mode not in ["2d", "3d"]:
        raise ValueError(f"Invalid mode '{configs.mode}'. Must be '2d' or '3d'")

    # Load model directly from checkpoint
    logging.info(f"Loading model in {configs.mode} mode from {checkpoint_file}")
    model = load_model_from_checkpoint(
        checkpoint_path=checkpoint_file,
        model_architecture=model_architecture,
        model_parameters=configs.model_parameters,
        device=device,
    )
    logging.info("Model loaded successfully")

    os.makedirs(output_dir, exist_ok=True)

    # Scan input directory for NIFTI files
    nifti_extensions = ["*.nii", "*.nii.gz"]
    nifti_files = []
    for ext in nifti_extensions:
        nifti_files.extend(
            glob.glob(os.path.join(input_dir, "**", ext), recursive=True)
        )

    if not nifti_files:
        raise ValueError(f"No NIFTI files found in {input_dir}")

    logging.info(f"Found {len(nifti_files)} NIFTI files")

    # Create datasets list from NIFTI files
    datasets = []
    for nifti_file in nifti_files:
        dataset = {
            "filename": os.path.abspath(nifti_file),
        }
        datasets.append(dataset)

    # Run inference based on mode
    if configs.mode == "3d":
        list_meta_dict = run_inference_3d(configs, datasets, output_dir, model)
    else:  # 2d
        list_meta_dict = run_inference_2d(configs, datasets, output_dir, model)

    # save simplified table
    results_df = pd.json_normalize(list_meta_dict)
    results_df.to_csv(os.path.join(output_dir, "results.csv"), index=False)
    logging.info(f"Results written to {output_dir}/results.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Unified 2D/3D Segmentation Inference")
    parser.add_argument(
        "--input_dir", required=True, type=str, help="directory containing NIFTI files"
    )
    parser.add_argument(
        "--output_dir", required=True, type=str, help="directory for output files"
    )
    parser.add_argument(
        "--modality",
        required=True,
        type=str,
        help="modality name (short_axis, long_axis_2ch, or long_axis_4ch)",
    )
    args = parser.parse_args()

    run_inference(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        config_name=args.modality,
    )
