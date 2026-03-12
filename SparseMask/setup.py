from setuptools import setup

# run in command line 
# conda install -c conda-forge pillow

setup(
    name="improved-diffusion",
    py_modules=["improved_diffusion"],
    install_requires=["blobfile>=1.0.5", "torch", "tqdm", "pillow", "numpy", "scipy", "nibabel"],
)
