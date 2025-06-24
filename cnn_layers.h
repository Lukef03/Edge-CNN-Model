#ifndef CNN_LAYERS_H
#define CNN_LAYERS_H

#include "tensor.h"

float Relu(float x);
void SoftMax(Tensor input, Tensor *output);
// void RepairOutput(Tensor *output, int output_height, int output_width, int num_channels, int num_filters);
void RepairOutputMD(Tensor *output, int num_filters, int num_channels, int output_width, int output_height);
void ConvolutionalLayer2d(Tensor input, Tensor *output, Tensor kernel, Tensor bias, int stride, int padding);
void MaxPooling2d(Tensor input, Tensor *output, int window_size, int stride, int padding);
void Flatten2d(Tensor input, Tensor *output);
void DenseLayer(Tensor input, Tensor *output, Tensor weights, Tensor bias, char *activation);
void DebugConv(float ****input, float ****kernel, float *biases, int in_channels, int in_height, int in_width, int kernel_height, int kernel_width, int filter_index, int out_y, int out_x);
void DebugPooling(float ****input, int in_channels, int in_height, int in_width, int window_size, int stride, int filter_index, int out_y, int out_x);
#endif