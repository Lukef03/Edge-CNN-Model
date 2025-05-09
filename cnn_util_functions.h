#pragma once

#include "tensor.h"
#include "cnn_weights.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>

void PrintShape(char *c, Tensor t);
void FreeTensorData(Tensor *t);
void RepairOutputMD(Tensor *output, int num_filters, int num_channels, int output_width, int output_height);
Tensor ApplyPadding(Tensor t, int padding, int output_height, int output_width);
int CalculateSamePadding(int input_size, int kernel_size, int stride);