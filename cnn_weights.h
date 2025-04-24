#pragma once

#include <stddef.h>
#include <stdio.h>
#include "tensor.h"

#define NUMBER_FILTERS 32
#define FILTER_SIZE 3
#define STEP_SIZE 1
#define POOL_SIZE 2
#define POOL_STEP 2
#define PADDING 0

#define CIFAR10_SIZE 32
#define CIFAR10_CLASSES 10

#define NUM_CONV_LAYERS 3
#define NUM_DENSE_LAYERS 2

#define TEST_BATCH_SIZE 100

Tensor conv2d_kernels[NUM_CONV_LAYERS];
Tensor conv2d_biases[NUM_CONV_LAYERS];

Tensor dense_weights[NUM_DENSE_LAYERS];
Tensor dense_biases[NUM_DENSE_LAYERS];

Tensor conv2d_output;
Tensor pooled_output;
Tensor flatten_output;
Tensor dense_output;
Tensor dense_output2;
Tensor softmax_output;

Prediction c_outputs[TEST_BATCH_SIZE];

FILE * log_file;
FILE * output_file;