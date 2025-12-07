# GPU Roofline Model Toy Project

This is a small toy project designed to calculate and plot a **Roofline model for GPUs** using **CUDA**. The main CUDA kernel used in this project is based on the implementation from the RRZE-HPC repository:
[https://github.com/RRZE-HPC/gpu-benches/tree/master/gpu-roofline](https://github.com/RRZE-HPC/gpu-benches/tree/master/gpu-roofline)

The project uses **CMake** for building and has been tested **only on Linux systems**.

---

## Tested GPUs

I have tested the project on the following GPUs:

* **NVIDIA RTX 3060**
* **NVIDIA Tesla K40m**
* **NVIDIA Tesla V100s**

Below is an example plot generated using the provided scripts:

![Roofline Plot](results/plot.png)

---

## How to Run the Test

The script `test.sh` is used to execute the benchmark. Before running it, you must adjust two settings manually.

### 1. Set the CUDA Architecture

Edit `test.sh` and set the correct architecture for your GPU. Examples:

* RTX 3060:

  ```sh
  CUDA_ARCHITECTURES=86
  ```

### 2. Set the Floating-Point Precision

Precision is hardcoded in `main.cu`. Edit the file and choose one of the following:

* For **float32**:

  ```c
  #define real float
  ```
* For **float64**:

  ```c
  #define real double
  ```

### Run the Test

After adjusting the settings:

```sh
./test.sh
```

This generates a file `stats.txt` containing the performance results. For my GPUs, the sample results are stored in the `results/` directory.

---

## Plotting the Data

You can generate a Roofline plot using the `plot.py` script:

```sh
python3 plot.py
```

### Required Python Packages

Make sure the following packages are installed:

* `numpy`
* `matplotlib`
* `pyqt5`

You can install them using:

```sh
pip install numpy matplotlib pyqt5
```

