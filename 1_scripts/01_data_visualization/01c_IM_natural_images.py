"""
A few of the natural images as they appear on the screen, in the correct aspect ratio.

The image set (naturalimages/images_natimg2800_all.mat) has 2800 images of 68 x 270 pixels (uint8).
Each image fills the whole display: azimuth -135 to 135 deg, elevation -16.7 to 50.2 deg (the screen
extent used in utils/rf_lib.plot_rf_screen), with the monitor edges at azimuth -45 and 45 deg.
That is 1.0 deg per pixel horizontally and 0.98 deg per pixel vertically, so drawing the image over
this extent with equal axis scaling shows each pixel (nearly) square, as on the screen.
Each image is made of three 90-deg panels, one per monitor; the outer panels are rotated/mirrored
versions of the middle one.
The models (04a onwards) only use the right half: azimuth 0 to 135 deg, 68 x 135 pixels (half of the
middle monitor and the right monitor). Note that utils.imagelib.load_natural_images(onlyright=True)
cuts differently: from column 180, i.e. only the right monitor (azimuth 45 to 135 deg).
"""

#%%
from utils.paths import goto_repo_root
goto_repo_root()
import numpy as np
import matplotlib.pyplot as plt
from utils.imagelib import load_natural_images
from utils.plot_lib import my_savefig
from utils.paths import pipeline_dir

figdir = pipeline_dir('01c_IM_natural_images', 'out')

#%% Load the images: (68 elevation pixels, 270 azimuth pixels, 2800 images)
natimgdata = load_natural_images()
nY, nX, nImages = natimgdata.shape
print('%d images of %d x %d pixels' % (nImages, nY, nX))

az_lims     = [-135, 135]   # deg, left and right edge of the display
el_lims     = [-16.7, 50.2] # deg, bottom and top of the display
monitor_edges = [-45, 45]   # deg, borders between the three monitors
print('%.2f deg/pixel horizontally, %.2f deg/pixel vertically'
      % (np.diff(az_lims)[0] / nX, np.diff(el_lims)[0] / nY))

# images shown in the example excerpt of 01b (session LPE11086_2023_12_16, trials 1000-1045):
example_images = [1283, 156, 2262, 755, 2053, 2682]

#%% Figure: the images on the full screen (left) and the right half used as model input (right).
nEx = len(example_images)
fig, axes = plt.subplots(nEx, 2, figsize=(10, 1.6 * nEx), gridspec_kw={'width_ratios': [2, 1]})
for i, im in enumerate(example_images):
    img = natimgdata[:, :, im]

    ax = axes[i, 0]  # full display
    ax.imshow(img, cmap='gray', vmin=0, vmax=255, interpolation='none',
              extent=[*az_lims, *el_lims], aspect='equal')
    for x in monitor_edges:
        ax.axvline(x, color='w', ls='--', lw=0.8)
    ax.axvline(0, color='r', ls=':', lw=0.8)
    ax.set_ylabel('Image %d\nElevation (deg)' % im, fontsize=8)
    ax.set_yticks([0, 25, 50])
    ax.set_xticks([-135, -90, -45, 0, 45, 90, 135])
    if i < nEx - 1:
        ax.set_xticklabels([])

    ax = axes[i, 1]  # right half = model input
    ax.imshow(img[:, nX // 2:], cmap='gray', vmin=0, vmax=255, interpolation='none',
              extent=[0, az_lims[1], *el_lims], aspect='equal')
    ax.axvline(monitor_edges[1], color='w', ls='--', lw=0.8)
    ax.set_yticks([0, 25, 50])
    ax.set_xticks([0, 45, 90, 135])
    if i < nEx - 1:
        ax.set_xticklabels([])

axes[0, 0].set_title('As on the screen (%d x %d px); dashed: monitor edges, red: azimuth 0' % (nY, nX), fontsize=9)
axes[0, 1].set_title('Model input: right half (%d x %d px)' % (nY, nX // 2), fontsize=9)
axes[-1, 0].set_xlabel('Azimuth (deg)')
axes[-1, 1].set_xlabel('Azimuth (deg)')
fig.tight_layout()
my_savefig(fig, figdir, 'NaturalImages_OnScreen')

# %%
