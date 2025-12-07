import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
from matplotlib.ticker import ScalarFormatter

matplotlib.use('Qt5Agg')
# Load the data from the file, skipping the header


def load_data(filename: str):
    os.system(f"cat {filename} | grep MAX | awk '{{print $3, $9}}' > data.txt")
    data = np.loadtxt("data.txt", skiprows=1)

    # Split into X and Y
    x = data[:, 0]  # flops_intensity
    y = data[:, 1]  # GFl/s
    return x, y



#  rtx_3060_float32.txt  rtx_3060_float64.txt  v100s_float32.txt  v100s_float64.txt
# os.system("cat /home/pit/mhd/roof/v100s_float32.txt | grep MAX | awk '{print $3, $9}' > data2.txt")

data_v100s_float32 = load_data("results/v100s_float32.txt")
data_v100s_float64 = load_data("results/v100s_float64.txt")
data_rtx3060_float32 = load_data("results/RTX3060_float32.txt")
data_rtx3060_float64 = load_data("results/RTX3060_float64.txt")
tesla_k40m_float32 = load_data("results/k40m_float32.txt")
tesla_k40m_float64 = load_data("results/k40m_float64.txt")



# Plot
plt.figure(figsize=(8, 5))
#plt.plot(x, y, marker='o', linestyle='-', color='b', label='Performance')
# loglog
plot_fun = plt.loglog
#plot_fun = plt.plot
plot_fun(data_v100s_float32[0], data_v100s_float32[1], marker='o', linestyle='-', color=('blue'), label='Tesla v100s float32')
plot_fun(data_rtx3060_float32[0], data_rtx3060_float32[1], marker='o', linestyle='-', color=('green'), label='RTX 3060 float32')
plot_fun(tesla_k40m_float32[0], tesla_k40m_float32[1], marker='o', linestyle='-', color=('red'), label='Tesla k40m float32')
#
plot_fun(data_v100s_float64[0], data_v100s_float64[1], marker='x', linestyle='-', color=('blue', 0.4), label='Tesla v100s float64')
plot_fun(data_rtx3060_float64[0], data_rtx3060_float64[1], marker='x', linestyle='-', color=('green', 0.4), label='RTX 3060 float64')
plot_fun(tesla_k40m_float64[0], tesla_k40m_float64[1], marker='x', linestyle='-', color=('red', 0.4), label='Tesla k40m float64')

# Labels and title
plt.xlabel("Flops per Byte (FLOP/Byte)")
plt.ylabel("Performance (GFlop/s)")
plt.title("Roofline Data Plot")
plt.grid(True)
plt.legend()


# Use scalar formatter for cleaner tick labels
ax = plt.gca()  # get current axes
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.ticklabel_format(style='plain')  # disable scientific notation

plt.tight_layout()
plt.show()
