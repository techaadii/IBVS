# IBVS

**Image-Based Visual Servoing (IBVS) Simulation using python**

## 🎯 Objective
Control the motion of a camera so that 2D image features converge to desired positions on the image plane — using only visual feedback.

## ⚙️ Implementation
- **Language:** Python  
- **Libraries:** NumPy, Matplotlib  
- **Control Law:** `v = -λ * (L⁺) * e`  
- **Projection:** Pinhole camera model

## 📈 Results
- **Feature convergence animation**
- **Error vs. Time plot**
- **Motion vector visualization**

| IBVS Animation | Error Plot | Motion Vectors |
|----------------|-------------|----------------|
| ![](results/2D/2D_Animation.gif) | ![](results/2D/2D_Error.png) | ![](results/2D/2D_MotionVector.png) |
| ![](results/3D/3D_IBVS_animation.gif) | ![](results/3D/3D_IBVS_error_plot.png) | ![](results/3D/3D_IBVS_trajectories.png) |

## 🧮 Theory
- See the derivation.pdf file
