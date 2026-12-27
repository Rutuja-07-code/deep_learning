# Day 1 — Introduction to Deep Learning

This folder contains the two hands-on exercises from the first lecture.

## Lab 1: MNIST handwritten digit classification

File: `lab1_mnist.py`

A fully connected neural network is trained on the MNIST dataset. The model:
- normalizes image pixel values,
- flattens each 28×28 image,
- uses a 128-unit Dense hidden layer with ReLU,
- uses a 10-unit Softmax output layer,
- trains for five epochs and reports validation metrics.

## Lab 2: CIFAR-10 CPU vs GPU timing

File: `lab2_cifar10_cpu_vs_gpu.py`

A small convolutional neural network is trained for one epoch on CIFAR-10. Run it once using a CPU and once using a GPU, then compare the elapsed times.

## Run locally

From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Run either lab:

```bash
python Day-01-Introduction/lab1_mnist.py
python Day-01-Introduction/lab2_cifar10_cpu_vs_gpu.py
```

For a GPU experiment, use a machine with a compatible TensorFlow GPU setup or run the script in Google Colab with a GPU runtime enabled.

**Note:** Training time and accuracy vary by hardware, TensorFlow version, and runtime. The first run downloads the datasets.
