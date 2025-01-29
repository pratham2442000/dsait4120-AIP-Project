# Group 16: Style Transfer Final Project

Authors: A. Deshpande, P. Johari, O. Milchi, & M. Smink

## Environment Setup Instructions

### Create Virutal Environment and Install Necessary Packages
```
$ conda create -n 4120 python=3.10
# If you want GPU enabled:
$ pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116 (FAST)
# If you are okay with potentially no GPU:
$ conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 cudatoolkit=11.6 -c pytorch
$ pip install -r requirements.txt
```

### Download/Unzip Model files

1. Go to [model zip file](https://drive.google.com/file/d/1HLxFaeMXduE6tWcNpbJfdHFTO2dy88Bn/view?usp=sharing) and download the file.
2. Unzip file and move models into `text/subnetworks/checkpoints/`.

#### Final `text/` directory should look like:
```
text/
  Noto_Color_Emoji/
    ...
  subnetworks/
    ...
    checkpoints/
      clip_text_embedding_transformer.pth
      groundingdino_swint_ogc.pth
      GroundingDINO_SwinT_OGC.py
      image_transformer.pth
      sam_vit_b_01ec64.pth
```