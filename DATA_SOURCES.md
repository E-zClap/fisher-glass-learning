# Data sets and pretrained networks

This repository contains programs, the source of the paper, and numerical results. It does not contain the image and text data sets, pretrained or trained networks, or the images with exchanged backgrounds. The only photographs are the two examples in Figure 2. They keep the rights of their sources.

| Source | Used for | Where to get it, and its terms |
|---|---|---|
| Waterbirds | images of birds, exchanged backgrounds, search, training | [original repository](https://github.com/kohpangwei/group_DRO) |
| CUB-200-2011 and its segmentations | birds, species, masks | [Caltech](https://www.vision.caltech.edu/datasets/cub_200_2011/), segmentations by Ryan Farrell |
| Places | backgrounds in Waterbirds | [Places](http://places2.csail.mit.edu/) |
| CivilComments-WILDS | audit of a text classifier | [WILDS](https://wilds.stanford.edu/datasets/#civilcomments) |
| MobileNetV3-small, trained on ImageNet | features and starting weights | [torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) |
| CLIP ViT-B/32 | direction from land to water | [source and license](https://github.com/openai/CLIP), [model card](https://huggingface.co/openai/clip-vit-base-patch32) |

The programs of this repository are available under the [MIT license](LICENSE). It does not cover the data sets, networks and photographs named above.
