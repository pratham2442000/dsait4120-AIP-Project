# Student Workspace for DSAIT4120 Applied Image Processing

Use this workspace to solve your final project projects for the course DSAIT4120 Applied Image Processing.

**Commit often** (at least once a day if you make any changes) and provide **meaningful commit messages** to document your progress while solving the programming tasks.

Update this readme with your own project description.

# Environment setup instructions

```
$ conda create -n 4120 python=3.10
# If you want GPU enabled:
$ pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116 (FAST)
# If you are okay with potentially no GPU:
$ conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 cudatoolkit=11.6 -c pytorch
$ pip install -r requirements.txt
```