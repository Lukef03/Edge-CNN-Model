#pragma once

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include "tensor.h"

#define CIFAR10_CLASSES 10


#define BATCH_SIZE 10000
// #define BATCH_SIZE 1

size_t layer_count;
Layer * model_layers;
// TODO apparently variable length arrays are at risk of stack overflow when they are too big. if the max is 10000 there may be some necessary adjustments to make
Prediction c_outputs[BATCH_SIZE];
int c_outputs_initialised;

FILE * log_file;
FILE * output_file;