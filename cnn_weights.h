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

#define BATCH_SIZE 100

Tensor conv2d_kernels[NUM_CONV_LAYERS];
Tensor conv2d_biases[NUM_CONV_LAYERS];

Tensor dense_weights[NUM_DENSE_LAYERS];
Tensor dense_biases[NUM_DENSE_LAYERS];

Tensor layer_output1;
Tensor layer_output2;

Tensor conv2d_output;
Tensor pooled_output;
Tensor flatten_output;
Tensor dense_output;
Tensor dense_output2;
Tensor softmax_output;

// TODO apparently variable length arrays are at risk of stack overflow when they are too big. if the max is 10000 there may be some necessary adjustments to make
Prediction c_outputs[BATCH_SIZE];
int c_outputs_initialised;

FILE * log_file;
FILE * output_file;