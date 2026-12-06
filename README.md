Research code accompanying Layerwise Proximal Alternating Linearized Minimization with Adaptive Backtracking for Convolutional Dictionary Learning.

This package contains the synchronous, full-batch CPU-parallel L-PALM solver with sparse coefficient storage and bounded candidate caching, together with two training examples. All images within one training run must have identical spatial dimensions. A single cropped-placement geometry is shared by the workers. Separate runs may use different image sizes.
