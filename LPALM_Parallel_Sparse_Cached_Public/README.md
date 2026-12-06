# L-PALM: parallel sparse convolutional dictionary learning with bounded caching

Research code accompanying **Layerwise Proximal Alternating Linearized Minimization with Adaptive Backtracking for Convolutional Dictionary Learning**.

This package contains the synchronous, full-batch CPU-parallel L-PALM solver with sparse coefficient storage and bounded candidate caching, together with two training examples. All images within one training run must have identical spatial dimensions. A single cropped-placement geometry is shared by the workers. Separate runs may use different image sizes.

## Requirements

- 64-bit MATLAB R2022b or later and Parallel Computing Toolbox.
- A local process-based cluster profile (`Processes` by default), sufficient worker slots, physical RAM and temporary disk space. Workers must be able to access the local staged image files.
- No manually started parallel pool, GPU, MEX, FFT library or Image Processing Toolbox is required.

Extract the archive and set the MATLAB current folder to this package's root. Use a clean MATLAB path so that another version of L-PALM does not shadow its functions. Check the available worker slots with `c = parcluster('Processes'); disp(c.NumWorkers);`.

## 1. Quick start without external data

```matlab
[result,X] = demo_fixed_images();
plot(result.history.iteration,result.history.objective,'o-');
xlabel('Sweep'); ylabel('Training objective');
D = result.D;
```

This example trains a shared dictionary on four synthetic 32-by-32 grayscale images using two workers. Both bounded caches are enabled by default. The solver returns the learned dictionary, sampled objective history, endpoint reconstruction metrics, and memory and cache statistics.

## 2. CIFAR-10 training

Download the official MATLAB-format CIFAR-10 archive from [the dataset website](https://www.cs.toronto.edu/~kriz/cifar.html) ([direct archive](https://www.cs.toronto.edu/~kriz/cifar-10-matlab.tar.gz)). Extract its five training batch files into `datasets/cifar-10-batches-mat/` under the package root, or supply their actual directory. The dataset is not included in this package.

Start with a small training example:

```matlab
[report,history,D] = demo_cifar10([],100,2,10);
```

The four inputs to `demo_cifar10` are `dataDir`, `numImages`, `workers`, and `maxIter`. An empty first input selects the default dataset directory.

### Full training set (50,000 images)

```matlab
cfg = struct();
cfg.dataDir = fullfile(pwd,'datasets','cifar-10-batches-mat');
cfg.numImages = 50000;
cfg.dataSeed = 1;
cfg.seed = 1;
cfg.preprocessing = 'local_cn';
cfg.atomSize = [11 11];
cfg.M = 100;
cfg.lambda = 1;
cfg.maxIter = 300;
cfg.logEvery = 10;
cfg.chunkSize = 128;
cfg.batchSize = 1024;
cfg.workers = 8;
cfg.workerThreads = 1;
cfg.clusterProfile = 'Processes';
cfg.cacheAMiB = 64;
cfg.cacheDMiB = 64;
cfg.maxKnownGiB = 8;
cfg.estimatedDensity = 0.01;
cfg.verbose = true;
cfg.saveResults = true;
cfg.outDir = fullfile(pwd,'results_CIFAR10_N50000');
[report,history,D] = run_cifar_parallel_sparse(cfg);
```

This is an illustrative full-set configuration, not a record of the exact settings of the authors' completed full-set experiment. Match the settings in the experimental record when reproducing a reported result. Adjust worker count, sweep budget and memory limits to the available hardware. Start with a small run before using all 50,000 images. Job logs are collected on completion, not streamed live.

`numImages` must be a multiple of ten between 10 and 50,000. A fixed `dataSeed` yields nested class-balanced training subsets. Only training batches are read. Images are decoded from CIFAR's RGB row-major representation, converted to grayscale with weights `[0.2989 0.5870 0.1140]`, locally contrast-normalized and mean-subtracted. `preprocessing='none'` disables local contrast normalization but retains imagewise mean subtraction. The `seed` controls Gaussian dictionary initialization followed by columnwise unit-norm normalization. Coefficients start at zero.

## 3. Training on your own uniformly sized images

```matlab
% Supply X: a real finite double H-by-W-by-J grayscale stack,
% already preprocessed, or a cell array of equal-size double images.
rng(1,'twister');
atomSize = [11 11];
M = 100;
D0 = randn(prod(atomSize),M);
D0 = D0./sqrt(sum(D0.^2,1));
opts = struct('atomSize',atomSize,'lambda',1,'workers',2, ...
    'workerThreads',1,'maxIter',300,'logEvery',50, ...
    'cacheAMiB',32,'cacheDMiB',64);
result = palm_cdl_parallel_sparse(X,D0,opts);
D = result.D;
```

Each image must be a nonempty H-by-W real finite double array. The third stack dimension indexes grayscale images, not color channels. Inconsistent image dimensions are rejected. The generic solver does not resize images, change the intensity scale, automatically preprocess inputs, or normalize the supplied dictionary. It validates unit-norm columns of `D0`. Worker count cannot exceed the number of images or cluster capacity. The optional `opts.dataRange` is a common positive scalar for PSNR/SSIM; otherwise each reference image's intensity range is used. The generic solver returns results in memory; the CIFAR driver also supports saving them.

## 4. Algorithm and cache settings

L-PALM minimizes the sum of half squared reconstruction errors and a signed L1 coefficient penalty, subject to unit-norm dictionary atoms. For common image size H-by-W and filter size h-by-w, every placement intersecting the observed image is retained. Each image has K=(H+h-1)(W+w-1) placements and h*w spatial layers. Its persistent coefficient matrix is a sparse M-by-K double array. Placement indexing, cropping, and the fixed layer order are shared across workers.

Each coefficient layer computes signed soft-thresholding candidates with the latest residual. Local trial quantities q, m and e are summed over workers. The exact composite test is `q <= 2*m - sigma*e` (zero steps are accepted). The dictionary is updated after all coefficient layers using the new coefficients and the columnwise spherical projection. Overlapping dictionary-induced image increments are summed before their squared norms are evaluated. The accepted image increment is used to maintain the residual, and the accepted directional quotient q/e predicts the next inverse step size when reliable. Rejected candidates do not modify coefficients, dictionary or residual.

The backtracking growth factors default to `tauA=tauD=2`, and the directional reliability threshold to `zeta=1e-12`. Coefficient curvature floors and decrease margins are initialized using `max(1,||D0||_2^2)` times 1e-8 and 1e-4, respectively. Dictionary floors and margins use `max(1,LDavg(A1))` times those same factors, where A1 is obtained after the first coefficient sweep. These constants remain fixed within a run. Explicit positive `cminA`, `cminD`, `sigmaA` and `sigmaD` overrides are supported. The solver uses a fixed sweep budget, not a stationarity-based stopping certificate.

Both caches are enabled by default:

| Option | Default | Purpose |
|---|---:|---|
| `cacheAMiB` | 32 | Per-worker bounded coefficient candidate cache |
| `cacheDMiB` | 64 | Per-worker bounded dictionary image-increment cache |
| `maxKnownGiB` | 8 | Logical array-payload guard across workers |
| `chunkSize` | 128 | Placement chunk size |
| `batchSize` | 1024 | Upper limit on local working batch size |

The coefficient cache retains a prefix of complete trial batches. Candidates use sparse CSC representation when that requires less logical storage, otherwise a temporary full batch. Only increment columns with nonzero coefficient displacement are retained; zero-displacement batches use a marker. The dictionary cache retains exact full-image increments Q_j for a prefix of local images. Accepted cached candidates are committed directly; only uncached portions are recomputed. Rejected trial caches are discarded. Capacity limits never truncate coefficients or change the acceptance condition. If a budget cannot accommodate a candidate, the same solver safely recomputes that portion after acceptance. There is no extra collective per block.

For a local shard with L images, complete dictionary-increment caching requires 8*H*W*L bytes. With 50,000 CIFAR-10 images distributed over eight workers, L=6250 and this is 48.828125 MiB per worker. The 64 MiB dictionary budget in the example accommodates that payload. Coefficient-cache demand depends on the actual trial candidates and must be measured; 64 MiB is an illustrative budget, not a guarantee of complete reuse. Increase budgets only when the hardware has sufficient memory. Budget zero is a supported limiting case of the same bounded streaming implementation.

## 5. Results and memory reporting

The CIFAR driver saves `palm_cdl_dictionary.mat` (`D`, `patch_size`) and `parallel_cifar_results.mat` (`report`, `history`, `selection`, `cfg`, `mem`, `result`) under `cfg.outDir/<configuration>/`. The configuration tag includes the two cache budgets. An identical tag in the same output directory overwrites its previous result; use separate output directories for separate launches.

| Output | Interpretation |
|---|---|
| `report.objective`, `report.objectivePerImage` | Global objective and objective per training image |
| `report.PSNR`, `report.SSIM`, `report.NCR_percent` | Training-image quality in the preprocessed domain and percentage of nonzero coefficients |
| `report.seconds` | End-to-end job time, including staging/startup/computation/collection, excluding loading and preprocessing |
| `report.workerLoopSeconds`, `history.wallSeconds` | Iteration-loop time and sampled cumulative loop times |
| `history.coefficientTrials`, `history.dictionaryTrials` | Cumulative trial counts |
| `report.coefficientStorageGiB` | Aggregate final allocated sparse coefficient payload estimate |
| `report.maxSweepCoefficientGiB` | Maximum coefficient payload measured at sweep boundaries |
| `report.maxWorkerLifetimePeakGiB` | Maximum single-worker process-lifetime memory high-water mark, where available |
| `report.coefficientCacheReuse_percent`, `report.dictionaryCacheReuse_percent` | Fractions of eligible accepted coefficient columns and dictionary images reused |
| `report.maxWorkerCoefficientCacheMiB`, `report.maxWorkerDictionaryCacheMiB` | Maximum recorded logical retained cache payload per worker, including rejected trials |
| `report.cache` | Detailed counts, reuse fractions, capacity limits and logical reservation |

Sparse coefficient payload is estimated as the sum of `16*nzmax(A_j)+8*(K+1)` bytes over images (FP64 values and 64-bit CSC indices). It includes allocated spare nonzero capacity. `denseCoefficientGiB` is only a hypothetical scalar reference for an FP64 full coefficient array; it does not allocate one. `coefficientStorageReduction` uses that reference. Both caches have separate block lifetimes, so the logical memory planner reserves `P*max(cacheAMiB,cacheDMiB)` MiB across P workers. The coefficient budget includes numeric/CSC arrays, masks and a small per-record allowance. The dictionary budget counts image-increment arrays. The logical estimates exclude various object headers, temporary copies, allocator overhead and MATLAB process memory. They are not whole-job peak memory measurements. `estimatedDensity` is a planning assumption, not a sparsity constraint, and `maxKnownGiB` is not a hard physical RAM limit. A large job may still exhaust memory or disk space. Cache reuse counts work units, including cached no-op batches, not percentages of runtime saved.

For large runs request at most three outputs from the CIFAR driver and one output from the generic solver. Their optional extra outputs collect all worker-local states and should not be requested for full-set training.

## 6. Source layout

| File/folder | Role |
|---|---|
| `palm_cdl_parallel_sparse.m` | Public fixed-size image solver and job orchestration |
| `parallel_cpu/` | Worker sweep, sparse layer candidates, dictionary steps, exact cached increments and quality aggregation |
| `core/` | Shared geometry, sparse initialization, input validation, preprocessing |
| `stepsize/`, `proximal/` | Curvature bounds, prediction and proximal operations |
| `diagnostics/` | Final objective and reconstruction-quality calculations |
| `run_cifar_parallel_sparse.m`, `load_cifar10_train.m` | CIFAR-10 training and deterministic data selection |
| `cifar_sparse_memory_estimate.m`, `cifar_process_peak.m` | Logical memory planning and process memory statistics |
| `demo_cifar10.m`, `demo_fixed_images.m` | Training examples |

## Citation and distribution

Please cite the accompanying L-PALM paper. Final bibliographic metadata should be added by the authors upon publication. CIFAR-10 is distributed separately by its original provider. The authors report successful training on all 50,000 CIFAR-10 training images with the cached parallel solver. This distribution preserves the retained MATLAB source files from the corrected cached implementation without changes to the solver. The package itself was checked for source integrity and archive completeness; it was not rerun in MATLAB in the packaging environment. No license has been assigned by this packaging step; the authors should confirm rights and supply the intended license before public distribution.
