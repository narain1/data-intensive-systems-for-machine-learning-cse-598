# Data-Intensive Systems for Machine Learning (ASU CSE 598, Spring 2024)

My coursework for CSE 598 at Arizona State University. The assignments go from using a framework (TensorFlow on MNIST), to building one: a reverse-mode autodiff engine in NumPy, then a small deep learning system with a C++ runtime, CUDA kernels and cuBLAS behind a Python graph API. A last assignment compares matrix multiplication speed in Scala. Course starter code supplied the scaffolding (file structure, tests, some helper ops). The parts described below under "What I built" are the pieces I wrote.

## What I built

### assignment1: TensorFlow on MNIST (`src/assignment1`)

- `a1a.py`: logistic regression with `tf.data` pipelines, a 784x10 Glorot-initialized weight and bias, softmax cross-entropy, Nadam (lr 0.1, batch 10000, 30 epochs), train and test accuracy per epoch, and TensorBoard summaries under `logs/logreg/`.
- `a2a.py`: the same model written as a `tf.Module` (`SimpleLinearLayer`).
- `a1b.py`: a Keras CNN: two Conv2D (64 and 128 filters, 3x3) + BatchNorm + ReLU + MaxPool blocks, then Flatten and a 10-way softmax Dense layer. Adam, batch 128, 25 epochs.
- `Dockerfile` runs `a1b.py` on the `tensorflow/tensorflow:2.5.1` image. `logreg_example.py` and `input_data.py` are TF1-style course starter files.

### assignment2: reverse-mode autodiff in NumPy (`src/assignment2`)

`autodiff.py` implements a computation graph with `Node`, `Op` subclasses (`Add`, `AddByConst`, `Mul`, `MulByConst`, `MatMul` with transpose flags, `Placeholder`, `ZerosLike`, `OnesLike`), Python operator overloading on `Node`, and:

- `gradients(output_node, node_list)`: walks the graph in reverse topological order, sums the partial adjoints arriving at each node, and calls each op's `gradient` to build new graph nodes for the backward pass. Because gradients are graph nodes, gradients of gradients work.
- `find_topo_sort`: DFS post-order topological sort.
- `Executor.run(feed_dict)`: evaluates the requested nodes in topological order.

`autodiff1.py` is a second, longer version of the same module; the tests import `autodiff.py`. `logs.txt` is debug output from a test run.

### assignment5: a small DL system with a CUDA backend (`src/assignment5`)

- C++ runtime (`src/`): `DLArray` (shape, ndim, device context, raw data pointer), a `DeviceAPI` interface with CPU (`cpu_device_api.cc`, aligned malloc/memcpy) and CUDA (`cuda_device_api.cc`, `cudaMalloc`/`cudaMemcpy`) implementations, and a C API (`c_runtime_api.cc`: `DLArrayAlloc`, `DLArrayFree`, `DLArrayCopyFromTo`) that dispatches on the device type.
- CUDA ops (`src/gpu_op.cu`): array fill, broadcast along a new leading axis, sum over axis 0, elementwise add and multiply (array-array and array-constant), ReLU and its gradient, row-wise softmax (max-subtracted), and matmul through `cublasSgemm` with transpose flags. Row-major inputs are handled by computing C^T = B^T A^T in cuBLAS's column-major convention. The softmax cross-entropy kernel was provided with the starter code.
- Python (`python/dlsys/`): `ndarray.py` wraps `DLArray` through `ctypes`. `gpu_op.py` exposes the kernels. `autodiff.py` extends the assignment2 graph with `ReduceSumAxisZero`, `BroadcastTo`, `SoftmaxCrossEntropy`, `Softmax`, `Relu`, `ReluGradient`, per-op `infer_shape`, and an `Executor` that infers all shapes from the feed shapes and, on GPU, preallocates one `NDArray` per node (`memory_plan`). With `ctx=None` it runs every op in NumPy instead.
- Tests (`tests/`): `test_gpu_op.py` checks each GPU op against NumPy. `mnist_dlsys.py` trains logistic regression and a 3-layer MLP on MNIST with either executor.

`src/assignment4.tar.gz` contains an earlier snapshot of this same `assignment5/` directory (no assignment4 code). In that snapshot, `gpu_op.cu` has only the provided cross-entropy kernel and `autodiff.py` has no `infer_shape` or `memory_plan` code.

### assignment8: matrix multiplication in Scala (`src/assignment8`)

Three 1000x1000 matmul programs, each an sbt project:

| Program | What it does |
| --- | --- |
| `hardcoded/mm_handcoded.scala` | Triple loop over `Array[Array[Int]]` (random ints below 100), one multiply, timed with `System.nanoTime` |
| `breeze/src/main/scala/MMBreeze.scala` | Breeze `DenseMatrix[Double]` multiply, one warm-up then 1000 runs, timed with `System.currentTimeMillis` |
| `scala/src/main/scala/MMBench.scala` | Breeze `DenseMatrix[Double]` multiply, 5 warm-up runs then 1000 runs (size and run count from args, default 1000 and 1000) |

Timings as recorded in `tabulation.txt` (machine not recorded):

```
hand coded matrix multiplication 22.883625182 seconds.
breeze implementation of matrix multiplication 26.821 s
scala implementation  30.775279475 seconds
```

These do not measure the same amount of work. The hand-coded figure is one integer multiply, and the two Breeze figures are each 1000 double-precision multiplies, so the table cannot be read as "hand-coded is fastest".

## Running

### assignment2 (CPU only)

```sh
cd src/assignment2
pip install numpy pytest
pytest autodiff_test.py
```

### assignment5 (needs an NVIDIA GPU for the GPU tests)

```sh
cd src/assignment5
make                                   # builds build/lib/libc_runtime_api.so
# Options: CUDA_DIR (default /usr/local/cuda), CUDA_LIB_DIR (default $CUDA_DIR/lib64),
# ARCH (default -gencode arch=compute_80,code=sm_80), for example:
#   make ARCH='-gencode arch=compute_86,code=sm_86'
export PYTHONPATH=$PWD/python
pytest tests/test_gpu_op.py
python tests/mnist_dlsys.py -m mlp -c gpu -l    # -c numpy for the NumPy executor
```

`mnist_dlsys.py` reads `mnist.pkl.gz` and tries to download it from deeplearning.net if it is missing. That host may no longer serve it, so you may need to place the file in `tests/` yourself.

### assignment1

```sh
cd src/assignment1
pip install -r requirements.txt
python a1a.py      # or a1b.py, a2a.py; downloads MNIST into data/mnist
```

### assignment8

Requires sbt. Run `sbt run` inside `hardcoded/`, `breeze/` or `scala/`.

## File layout

| Path | Contents |
| --- | --- |
| `src/assignment1/` | TensorFlow logistic regression and CNN on MNIST, Dockerfile |
| `src/assignment2/` | NumPy reverse-mode autodiff and its tests |
| `src/assignment4.tar.gz` | Earlier snapshot of `assignment5/` |
| `src/assignment5/src/` | C++ runtime and CUDA kernels |
| `src/assignment5/python/dlsys/` | Python graph, executor, ctypes bindings |
| `src/assignment5/tests/` | GPU op tests and MNIST training script |
| `src/assignment8/` | Scala matmul programs and `tabulation.txt` |

## What was verified

- assignment2: all 10 test functions in `autodiff_test.py` pass (Python 3.14, NumPy 2.3.5, CPU). pytest was not installed, so they were run by calling each `test_*` function directly.
- assignment5 on an RTX 3090 (CUDA 12.8, `make ARCH='-gencode arch=compute_86,code=sm_86'`): all 12 tests in `test_gpu_op.py` pass. `mnist_dlsys.py -m all -e 10` reaches 92.23% validation accuracy for logistic regression and 97.18% for the MLP with the GPU executor (4.6 s for both), against 92.23% and 97.17% with the NumPy executor (6.4 s). The NumPy executor was checked on a small softmax regression graph with random data: the loss matches a NumPy reference, and dW matches a finite-difference gradient once divided by the batch size (the `SoftmaxCrossEntropy` gradient from the starter code is not divided by the batch size).
- assignment1 and assignment8 were not run (no TensorFlow or sbt on that machine).

## Limitations

- Course work, not a library: hyperparameters are constants in the scripts, and there is no packaging.
- assignment5 allocates a new cuBLAS handle on every matmul call, and the softmax kernel uses one thread per row.
- The assignment8 Scala programs do not measure equal work (see above), and the `hardcoded/` sbt project declares Spark dependencies that the code does not use.
