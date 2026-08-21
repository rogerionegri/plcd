#### Link
* Download the datasets from:
  https://drive.google.com/drive/folders/1NVymoC8444awt5PA828YI97pTDy4rc1g?usp=sharing

#### Image Dataset Description
* The TIFF files contain spatial observations comprising time series of Sentinel-1 SAR covariates and three response variables.
* `x`: longitude coordinate.
* `y`: latitude coordinate.
* `<t>_VV` and `<t>_VH`: Sentinel-1 VV and VH bands at temporal position `<t>`, where `<t>` ranges from 0 to 17.
* `pseudosamples_rho1`, `pseudosamples_rho2`, and `pseudosamples_rho3`: response variables associated with each observation.
* Each dataset therefore contains 18 temporal positions, two covariates per temporal position, and three response variables.
* The temporal index represents the sequence order rather than a specific calendar date.

#### Reference Samples
* The reference samples are provided in Shapefile format in the `samples` folder.
* The suffixes `_PA` and `_TK` refer to Area 1 and Area 2, respectively.