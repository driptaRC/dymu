# DYMU
Controllable Dynamic Multi-task Architectures

### Overview
This repository is a PyTorch implementation of the paper [Controllable Dynamic Multi-task Architectures](https://arxiv.org/abs/2203.14949) published at [CVPR 2022](http://cvpr2022.thecvf.com/). 

### Dependencies
Create a conda environment with `environment.yml`.

### Training
- Train supernet 
```
python train_supernet.py --out-dir <supernet save path>
```
- Train edge hypernet
```
python train_hypernet_edge.py --supernet-path <supernet checkpoint> --out-dir <edge hypernet save path>
```
- Train weight hypernet
```
python train_hypernet_weight.py --supernet-path <supernet checkpoint from prev. step> --hypernet-edge-path <edge hypernet checkpoint> --out-dir <weight hypernet save path>
```
### Testing
```
python metrics.py --supernet-path <supernet checkpoint from prev. step> --hypernet-edge-path <edge hypernet checkpoint> --hypernet-weight-path <weight hypernet checkpoint> --out-dir <save dir>
```

### Citation
If you use this code in your research please consider citing
```
@InProceedings{Raychaudhuri_2022_CVPR,
    author    = {Raychaudhuri, Dripta S. and Suh, Yumin and Schulter, Samuel and Yu, Xiang and Faraki, Masoud and Roy-Chowdhury, Amit K. and Chandraker, Manmohan},
    title     = {Controllable Dynamic Multi-Task Architectures},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {10955-10964}
}
```
