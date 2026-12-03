# SNR-ND Python package

SNR-ND forms FFT or partial-Fourier POCS images, normalizes them using noise
calibration measurements, and runs the public
[SNRAware](https://github.com/microsoft/SNRAware) small, medium or large model.
It saves the original, normalized and denoised images with calibration,
background noise and denoising QC.

**Start with the [repository README](https://github.com/tj-rnd/SNR-ND/blob/main/README.md).**
It contains the complete first installation and setup, including GPU dependencies,
model download, input preparation and a run command. All working folders stay
inside the local repository. [More usage and troubleshooting](https://github.com/tj-rnd/SNR-ND/blob/main/Documentation/STANDALONE.md)
are available separately.

For package development after setup, from the repository root:

```bash
python -m pip install './Code[test,mrd]'
snr-nd --help
python -m pytest Code/tests -q
```

Use Python 3.12. This install includes NumPy/SciPy, test dependencies and the
Python readers for MRD1 HDF5 and MRD2 binary. CUDA-enabled PyTorch, the SNRAware
source folder and a trained checkpoint are set up separately as shown in the guide.

`python -m snr_nd.standalone` runs the same command as `snr-nd`.

Supplied noise calibration measurements remain the default. Identified imaging-line
proxies require the explicit `--allow-imaging-proxy-calibration` option for the
standalone pipeline. See [input formats](https://github.com/tj-rnd/SNR-ND/blob/main/Documentation/INPUT_FORMATS.md)
for the experimental route, provenance checks and scientific limitations.

This package is MIT-licensed. Both the source distribution and wheel include
the license text; third-party software and model checkpoints retain their own licenses.
