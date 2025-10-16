# mouse_cardiac_mri_segmentation
Code for publication "Improved cardiac MRI and fully automated image analysis enable comprehensive cardiovascular phenotyping in mouse models of heart failure"

## Setup

Requires python3.14. This installation assumes you're running on a Linux system, preferably with a CUDA-enabled GPU (otherwise, the code will run very slowly). 

Set up the environment with these commands:

```
# create a new virtual environment
python -m venv venv
. venv/bin/activate

# if you have a GPU, run this command
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 

# if you don't have a GPU, uncomment and run this command instead of the above
#pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# install other dependencies
pip install munch nibabel numpy pandas PyYAML scikit-image torchio opencv-python matplotlib
```

If you run into version issues, try installing the specific versions listed in `requirements.txt`:

```
pip install -r requirements.txt
```

## Usage

To generate segmentations and summary metrics, run this command from the repo root directory:

```
python inference_segmentation.py <input_dir> <output_dir> <modality>
```

* `input_dir` should be a directory of .nii (or .nii.gz) files.
* `output_dir` is where outputs will be saved.
* `modality` should be one of: `short_axis`, `long_axis_4ch`, `long_axis_2ch`.

## Example scans

Some example scans for the 3 possible input modalities are included in the `example_scans/` directory. To run inference on these:

```
python inference_segmentation.py example_scans/short_axis test_outputs/short_axis short_axis
python inference_segmentation.py example_scans/long_axis_4ch test_outputs/long_axis_4ch long_axis_4ch
python inference_segmentation.py example_scans/long_axis_2ch test_outputs/long_axis_2ch long_axis_2ch
```

## Outputs

The script generates several output files organized into subdirectories:

```
output_dir/
├── results.csv              # Quantitative measurements (main output)
├── masks/                   # Segmentation masks as NIFTI files
│   └── *.nii               
└── visualizations/          # Video and plot outputs
    ├── *_video.mp4         # Animated segmentation overlays
    └── *_wall_thickness.png # Wall thickness analysis plots (3D only)
```

### Output Files

#### `results.csv`
The primary output containing quantitative measurements for each input file. Columns vary by modality:

**All Modalities:**
- `filename`: Path to the input NIFTI file
- `index_ED`: Frame index identified as end-diastole (maximum ventricular filling)
- `index_ES`: Frame index identified as end-systole (minimum ventricular filling)

**Short Axis (3D) Specific Columns:**
- `LVEDV`: Left ventricular end-diastolic volume (mm³)
- `LVESV`: Left ventricular end-systolic volume (mm³) 
- `LVSV`: Left ventricular stroke volume (LVEDV - LVESV, mm³)
- `LVEF`: Left ventricular ejection fraction (LVSV/LVEDV)
- `LVM`: Left ventricular mass (g)
- `RVEDV`: Right ventricular end-diastolic volume (mm³)
- `RVESV`: Right ventricular end-systolic volume (mm³)
- `RVSV`: Right ventricular stroke volume (mm³)
- `RVEF`: Right ventricular ejection fraction
- `wED1-wED17`: Wall thickness measurements at end-diastole for 17 AHA segments (mm)
- `wES1-wES17`: Wall thickness measurements at end-systole for 17 AHA segments (mm)

**Long Axis (2D) Specific Columns:**
- `LA_max`: Maximum left atrial area across all cardiac phases (mm²)
- `LA_min`: Minimum left atrial area across all cardiac phases (mm²)

#### `masks/*.nii`
Segmentation masks in NIFTI format matching the input image dimensions. Pixel values represent different cardiac structures:
- `0`: Background
- `1`: Left ventricular blood pool
- `2`: Left ventricular myocardium  
- `3`: Right ventricular blood pool (short axis only)
- `4`: Left atrial blood pool (long axis 4-chamber only)

#### `visualizations/*_video.mp4`
Animated videos showing the original image with segmentation contours overlaid for all cardiac phases. Useful for visual quality assessment of the segmentation.

#### `visualizations/*_wall_thickness.png` (3D only)
Detailed visualization of wall thickness measurements showing:
- Original image slices at diastole and systole
- Polar coordinate transformations
- AHA 17-segment model overlay
- Thickness measurements for each segment

