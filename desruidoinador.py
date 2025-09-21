#!/usr/bin/env python
__author__ = "Tu Nombre"
__license__ = "Libre uso académico"

"""
Aplicación de filtros de denoising y mejora de contraste a una imagen DICOM.
Versión estructurada al estilo didáctico de Sreenivas Bhattiprolu.

Filtros implementados:
- Gaussian
- Bilateral
- Total Variation (TV)
- Wavelet
- Shift Invariant Wavelet
- Anisotropic Diffusion
- Non-Local Means (Skimage)
- Non-Local Means (OpenCV corregido)
- BM3D
- CLAHE (mejora de contraste adaptativa)

Se guarda una imagen procesada por cada filtro + un collage final.
"""

import matplotlib.pyplot as plt
import pydicom
from skimage import img_as_float
from skimage.restoration import (
    denoise_tv_chambolle, denoise_bilateral,
    denoise_wavelet, cycle_spin, denoise_nl_means, estimate_sigma
)
from scipy import ndimage as nd
import cv2
import bm3d
import diplib as dip
import numpy as np
import os

# ============================
# Leer DICOM y guardar como TIFF
# ============================
dataset = pydicom.dcmread("cerebro.dcm")
img = img_as_float(dataset.pixel_array)

os.makedirs("resultados1", exist_ok=True)
plt.imsave("resultados1/cerebro_original.tiff", img, cmap="gray")
print("Imagen original cargada y guardada en 'resultados1/cerebro_original.tiff'")

# Para simplificar, usaremos la misma imagen como "ruidosa"
noisy_img = img

##########################################################################
# Gaussian
##########################################################################
gaussian_img = nd.gaussian_filter(noisy_img, sigma=1)
plt.imsave("resultados1/Gaussian_smoothed.tiff", gaussian_img, cmap="gray")
print("✔ Gaussian filtrado guardado.")

##########################################################################
# Bilateral
##########################################################################
bilateral_img = denoise_bilateral(noisy_img, sigma_spatial=5, channel_axis=None)
plt.imsave("resultados1/Bilateral_smoothed.tiff", bilateral_img, cmap="gray")
print("✔ Bilateral filtrado guardado.")

##########################################################################
# Total Variation (TV)
##########################################################################
tv_img = denoise_tv_chambolle(noisy_img, weight=0.05, channel_axis=None)
plt.imsave("resultados1/TV_smoothed.tiff", tv_img, cmap="gray")
print("✔ Total Variation filtrado guardado.")

##########################################################################
# Wavelet
##########################################################################
wavelet_img = denoise_wavelet(noisy_img, method='BayesShrink', mode='soft',
                              rescale_sigma=True, channel_axis=None)
plt.imsave("resultados1/Wavelet_smoothed.tiff", wavelet_img, cmap="gray")
print("✔ Wavelet filtrado guardado.")

##########################################################################
# Shift Invariant Wavelet
##########################################################################
denoise_kwargs = dict(channel_axis=None, wavelet='db1', method='BayesShrink',
                      rescale_sigma=True)
shiftinv_img = cycle_spin(noisy_img, func=denoise_wavelet, max_shifts=3,
                          func_kw=denoise_kwargs, channel_axis=None)
plt.imsave("resultados1/ShiftInvWavelet_smoothed.tiff", shiftinv_img, cmap="gray")
print("✔ Shift Invariant Wavelet filtrado guardado.")

##########################################################################
# Anisotropic Diffusion
##########################################################################
dip_img = dip.Image(noisy_img)
aniso_img = np.array(dip.RobustAnisotropicDiffusion(
    dip_img, iterations=15, sigma=10, stepSizeLambda=0.2))
plt.imsave("resultados1/Anisotropic_denoised.tiff", aniso_img, cmap="gray")
print("✔ Anisotropic Diffusion filtrado guardado.")

##########################################################################
# NLM Skimage
##########################################################################
sigma_est = np.mean(estimate_sigma(noisy_img, channel_axis=None))
nlm_skimg = denoise_nl_means(noisy_img, h=1.0 * sigma_est, fast_mode=True,
                             patch_size=5, patch_distance=3, channel_axis=None)
plt.imsave("resultados1/NLM_skimage_denoised.tiff", nlm_skimg, cmap="gray")
print("✔ NLM (Skimage) filtrado guardado.")

##########################################################################
# NLM OpenCV (corregido con normalización)
##########################################################################
noisy_8bit = cv2.normalize(noisy_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
nlm_cv2_8bit = cv2.fastNlMeansDenoising(noisy_8bit, None, h=7, templateWindowSize=7, searchWindowSize=21)
nlm_cv2 = nlm_cv2_8bit.astype(np.float32) / 255.0
plt.imsave("resultados1/NLM_OpenCV_denoised.tiff", nlm_cv2, cmap="gray")
print("✔ NLM (OpenCV) filtrado guardado (corregido).")

##########################################################################
# BM3D
##########################################################################
bm3d_img = bm3d.bm3d(noisy_img, sigma_psd=0.1, stage_arg=bm3d.BM3DStages.ALL_STAGES)
plt.imsave("resultados1/BM3D_denoised.tiff", bm3d_img, cmap="gray")
print("✔ BM3D filtrado guardado.")

##########################################################################
# CLAHE (Contrast Limited Adaptive Histogram Equalization)
##########################################################################
img_8bit = cv2.normalize(noisy_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
clahe_img = clahe.apply(img_8bit)
clahe_img = clahe_img.astype(np.float32) / 255.0
plt.imsave("resultados1/CLAHE_enhanced.tiff", clahe_img, cmap="gray")
print("✔ CLAHE aplicado y guardado.")

print("\n✅ Todas las imágenes procesadas se guardaron en la carpeta 'resultados1/'")

##########################################################################
# COLLAGE FINAL
##########################################################################
images = {
    "Original": img,
    "Gaussian": gaussian_img,
    "Bilateral": bilateral_img,
    "TV": tv_img,
    "Wavelet": wavelet_img,
    "ShiftInv Wavelet": shiftinv_img,
    "Anisotropic": aniso_img,
    "NLM Skimage": nlm_skimg,
    "NLM OpenCV": nlm_cv2,
    "BM3D": bm3d_img,
    "CLAHE": clahe_img,
}

cols = 3
rows = (len(images) + cols - 1) // cols

plt.figure(figsize=(15, 5*rows))
for i, (name, im) in enumerate(images.items()):
    plt.subplot(rows, cols, i + 1)
    plt.imshow(im, cmap="gray")
    plt.title(name, fontsize=10)
    plt.axis("off")

plt.tight_layout()
plt.savefig("resultados1/collage_resultados.png", dpi=200)
plt.close()

print("✅ Collage generado en 'resultados1/collage_resultados.png'")
