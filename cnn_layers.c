#include "cnn_layers.h"
#include "cnn_weights.h"
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

void DebugConv(float ****input,
               float ****kernel,
               float *biases,
               int in_channels, int in_height, int in_width, int kernel_height, int kernel_width,
               int filter_index,
               int out_y, int out_x)
{
    int batch_index = 0;

    float sum = 0.0f;
    fprintf(log_file, "Convolution at output[%d, %d] with filter %d:\n", out_y, out_x, filter_index);
    int channel_limit = 6;

    for (int c = 0; c < in_channels; c++)
    {
        if (c < channel_limit)
        {
            fprintf(log_file, "\nChannel %d:\n", c);
            fprintf(log_file, "Input patch:\n");
        }

        for (int ky = 0; ky < kernel_height; ky++)
        {
            for (int kx = 0; kx < kernel_width; kx++)
            {
                int in_y = out_y + ky;
                int in_x = out_x + kx;
                float val = input[batch_index][c][in_y][in_x];
                if (c < channel_limit) fprintf(log_file, "%6.6f ", val);
            }
            if (c < channel_limit) fprintf(log_file, "\n");
        }

        if (c < channel_limit) fprintf(log_file, "Kernel weights:\n");
        for (int ky = 0; ky < kernel_height; ky++)
        {
            for (int kx = 0; kx < kernel_width; kx++)
            {
                float kval = kernel[ky][kx][c][filter_index];
                if (c < channel_limit) fprintf(log_file, "%6.6f ", kval);
            }
            if (c < channel_limit) fprintf(log_file, "\n");
        }

        if (c < channel_limit) fprintf(log_file, "Dot product steps:\n");
        for (int ky = 0; ky < kernel_height; ky++)
        {
            for (int kx = 0; kx < kernel_width; kx++)
            {
                int in_y = out_y + ky;
                int in_x = out_x + kx;
                float val = input[batch_index][c][in_y][in_x];
                float kval = kernel[ky][kx][c][filter_index];
                if (c < channel_limit) fprintf(log_file, "%6.6f * %6.6f = %6.6f\n", val, kval, val * kval);
                sum += val * kval;
            }
        }
    }

    float bias = biases[filter_index];
    fprintf(log_file, "\nSum: %.6f\n", sum);
    fprintf(log_file, "Bias: %.6f\n", bias);
    sum += bias;
    fprintf(log_file, "Sum + Bias: %.6f\n", sum);
    float relu = sum > 0 ? sum : 0;
    fprintf(log_file, "ReLU Output: %.6f\n", relu);
}

void DebugPooling(float ****input,
                  int in_channels, int in_height, int in_width, int window_size, int stride,
                  int filter_index,
                  int out_y, int out_x)
{
    int batch_index = 0;

    float sum = 0.0f;
    fprintf(log_file, "pooling at output[%d, %d] with filter %d:\n", out_y, out_x, filter_index);

    fprintf(log_file, "Input patch:\n");
    float max_val = -FLT_MAX;
    for (int ky = 0; ky < window_size; ky++)
    {
        for (int kx = 0; kx < window_size; kx++)
        {
            int in_y = out_y * stride + ky;
            int in_x = out_x * stride + kx;
            float val = input[batch_index][filter_index][in_y][in_x];
            fprintf(log_file, "%6.6f ", val);
            if (val > max_val)
            {
                max_val = val;
            }
        }
        fprintf(log_file, "\n");
    }
    fprintf(log_file, "kernel Output: %.6f\n", max_val);
}

void PrintShape(char *s, Tensor t)
{
    fprintf(log_file, "[] %s shape: t.num_elements=%d, t.shape=[%d, %d, %d, %d]\n", s, t.num_elements, t.shape[0],
            t.shape[1], t.shape[2], t.shape[3]);
    fprintf(log_file, ":: %s data:\n", s);
    int flag_counter = 0;
    for (size_t f = 0; f < t.shape[0]; f++)
    {
        for (size_t c = 0; c < t.shape[1]; c++)
        {
            for (size_t w = 0; w < t.shape[2]; w++)
            {
                for (size_t h = 0; h < t.shape[3]; h++)
                {
                    if (flag_counter < 1000)
                    {
                        fprintf(log_file, t.data[f][c][w][h] == 0 ? "0 " : "%.6f ", t.data[f][c][w][h]);
                        flag_counter++;
                    }
                    else
                    {
                        fprintf(log_file, "\n");
                        return;
                    }
                }
                fprintf(log_file, "\n");
            }
            fprintf(log_file, "\n");
        }
        fprintf(log_file, "\n");
    }
    fprintf(log_file, "\n");
}

// void VisualiseTensor(char *s, Tensor t)
// {
//     PrintShape(s, t);
//     fprintf(log_file, ":: %s data: \n", s);
//     for (size_t i = 0; i < t.shape[0]; i++)
//     {
//         fprintf(log_file, "\n    |");
//         for (size_t j = 0; j < t.shape[1]; j++)
//         {
//             fprintf(log_file, " %.3f |", t.data[i * t.shape[0] + j]);
//         }
//         fprintf(log_file, "\n");
//     }
//     fflush(stdout);
// }
// Relu activation function
// simply converts negative values to 0
float Relu(float x)
{
    // fprintf(log_file, "Reluing x: %f\n", x);

    // if (x < 0) fprintf(log_file, "Relued %.6f to 0", x);

    return (x > 0) ? x : 0;
}

// Softmax activation function
// is used to convert the dense output into a probability distribution
// should function as similar to the sigmoid function which would be used for binary classification
void SoftMax(Tensor input, Tensor *output)
{
    RepairOutputMD(output, 1, 1, 1, 10);
    output->type = input.type;
    fprintf(log_file, "\n|| SOFTMAXING\n");
    PrintShape("softmax input", input);
    // output->data[i] = exp(input.data[i]);
    float max_input = -FLT_MAX;
    for (int i = 0; i < input.num_elements; i++)
        if (input.data[0][0][0][i] > max_input) max_input = input.data[0][0][0][i];

    float sum = 0.0f;
    for (int i = 0; i < input.num_elements; i++)
    {
        output->data[0][0][0][i] = exp(input.data[0][0][0][i] - max_input);
        sum += output->data[0][0][0][i];
    }

    for (int i = 0; i < input.num_elements; i++)
        output->data[0][0][0][i] /= sum;

    PrintShape("softmax output", *output);
}
// meant to serve as a way to reuse output tensors and perform resizing formulas on the data array
void RepairOutputMD(Tensor *output, int num_filters, int num_channels, int output_width, int output_height)
{
    if (output->data != NULL)
    {

        // need tio free each dimension individually
        for (size_t i = 0; i < output->shape[0]; i++)
        {
            for (size_t j = 0; j < output->shape[1]; j++)
            {
                for (size_t k = 0; k < output->shape[2]; k++)
                {
                    if (output->data[i][j][k] != NULL)
                    {
                        free(output->data[i][j][k]);
                        output->data[i][j][k] = NULL;
                    }
                }
                if (output->data[i][j] != NULL)
                {
                    free(output->data[i][j]);
                    output->data[i][j] = NULL;
                }
            }
            if (output->data[i] != NULL)
            {
                free(output->data[i]);
                output->data[i] = NULL;
            }
        }
        if (output->data != NULL)
        {
            free(output->data);
            output->data = NULL;
        }
    }

    fprintf(log_file, "attempting calloc with h: %d, w: %d, c: %d, f: %d\n", output_height, output_width, num_channels,
            num_filters);
    fflush(stdout);

    output->num_elements = output_height * output_width * num_channels * num_filters;

    // perform calloc in same manner as freeing data earlier
    output->data = calloc(num_filters, sizeof(float ***));
    if (!output->data)
    {
        perror("X Error: Memory allocation failed for output.data 0\n");
        // error catch may be incomplete. do i need to free previously successful allcoations?
        output->num_elements = 0;
        return;
    }
    for (size_t i = 0; i < num_filters; i++)
    {
        output->data[i] = calloc(num_channels, sizeof(float **));
        if (!output->data[i])
        {
            perror("X Error: Memory allocation failed for output.data[i]\n");
            output->num_elements = 0;
            return;
        }
        for (size_t j = 0; j < num_channels; j++)
        {
            output->data[i][j] = calloc(output_width, sizeof(float *));
            if (!output->data[i][j])
            {
                perror("X Error: Memory allocation failed for output.data[i][j]\n");
                output->num_elements = 0;
                return;
            }
            for (size_t k = 0; k < output_width; k++)
            {
                output->data[i][j][k] = calloc(output_height, sizeof(float));
                if (!output->data[i][j][k])
                {
                    perror("X Error: Memory allocation failed for output.data[i][j][k]\n");
                    output->num_elements = 0;
                    return;
                }
            }
        }
    }
    output->shape[3] = output_height;
    output->shape[2] = output_width;
    output->shape[1] = num_channels;
    output->shape[0] = num_filters; // should always be 1
    fprintf(log_file, "Repaired output: num_elements=%d, shape=[%d, %d, %d, %d]\n", output->num_elements,
            output->shape[0], output->shape[1], output->shape[2], output->shape[3]);
}

// Convolutional layers extract spacial features from the input
// therefore they should not be fully connected to the previous layer
// the kernel is a small matrix window that will slide across the input tensor and
// multiply each value within the window with the overlaid or corresponding value from the input
// the output will receive the sum of these products per window slide
// lack of presence of a stride characteristic (see pooling function) will mean that the kernel positions will overlap
// (assume stride == 1)
void ConvolutionalLayer2d(Tensor input, Tensor *output, Tensor kernel, Tensor bias)
{
    fprintf(log_file, "\n|| CONVOLUTIONING\n");
    // VisualiseTensor("convolution input", input);
    // VisualiseTensor("kernel", kernel);
    PrintShape("input", input);
    PrintShape("kernel", kernel);
    // PrintShape("bias", bias);
    int output_height = input.shape[3] - kernel.shape[0] + 1;
    int output_width = input.shape[2] - kernel.shape[1] + 1;
    RepairOutputMD(output, 1, kernel.shape[3], output_width, output_height);
    int flag_counter = 0;
    int flag_limit = 3;
    // for (size_t fi = 0; fi < input.shape[3]; fi++) // for each input filter
    //{
    for (size_t f = 0; f < kernel.shape[3]; f++) // for each filter. defines output neurons quantity
    {
        for (size_t w = 0; w < output_width; w++) // consider converting to input based indexing
        // for (size_t w = 0; w < input.shape[0] - kernel.shape[0]; w++)//assumes stride 1. variable stride not yet
        // implemented
        {
            for (size_t h = 0; h < output_height; h++)
            // for (size_t h = 0; h < input.shape[1] - kernel.shape[1]; h++)
            {
                float sum = 0.0f;
                for (size_t c = 0; c < kernel.shape[2];
                     c++) // input channels represents the output of the previous layer
                {
                    // if (flag_counter < flag_limit)
                    // fprintf(log_file, "\n= channel %zi\n", c);
                    // if (c > 2)
                    // {
                    //     flag = 0;
                    // }
                    for (size_t kh = 0; kh < kernel.shape[1]; kh++)
                    {
                        for (size_t kw = 0; kw < kernel.shape[0]; kw++)
                        {
                            // if (flag_counter < flag_limit)
                            // {
                            //    fprintf(log_file, "%6.6f ", kernel.data[kh][kw][c][f]);
                            // }
                            // fprintf(log_file, "kh: %d kw: %d\n", kh, kw);
                            // previous loops are based on output, which, in terms of indexing, should be a subset of
                            // the input, creating a natural barrier against leaving index bounds int row = h + kh; int
                            // col = w + kw; apply dot product formula of kernel weights and the input inside the kernel
                            // window if (row >= 0 && row < input.shape[3] && col >= 0 && col < input.shape[2])
                            // {
                            // size_t input_index = c * input.shape[1] * input.shape[2] + row * input.shape[2] + col;
                            // // size_t input_index = f * input.shape[3] + c * input.shape[2] + row * input.shape[1] +
                            // col;
                            // // size_t input_index = c * input.shape[0] * input.shape[1] + row * input.shape[1] + col;
                            // // size_t input_index = fi * input.shape[2] * input.shape[1] * input.shape[0] + c *
                            // input.shape[0] * input.shape[1] + row * input.shape[1] + col;

                            // size_t kernel_index = f * kernel.shape[0] * kernel.shape[1] * kernel.shape[2] +
                            //                       c * kernel.shape[0] * kernel.shape[1] +
                            //                       kh * kernel.shape[1] + kw;
                            // sum += input.data[input_index] * kernel.data[kernel_index];
                            // fprintf(log_file, "input shape: %d %d %d %d\n", input.shape[0], input.shape[1],
                            // input.shape[2], input.shape[3]); fprintf(log_file, "filter: %zd, channel: %zd, row: %d,
                            // col: %d\n", f, c, row, col);
                            float a = input.data[0][c][w + kw][h + kh];
                            float b = kernel.data[kw][kh][c][f];
                            sum += a * b; // separated so that a segmentation fault will show which line its from
                            // if (0)
                            // {
                            //     fprintf(log_file, "input: %.6f weight %.6f sum: %.6f\n", input.data[0][c][kw + w][kh
                            //     + h], kernel.data[kh + h][kw + w][c][f], sum);
                            // }
                            // }
                            // else{fprintf(log_file, "X ERROR: skipped sum application");}
                        }
                        // if (flag_counter < flag_limit)
                        // {
                        //     fprintf(log_file, "\n");
                        // }
                    }
                }
                // float relu_sum = Relu(sum + bias.data[0][0][0][f]);//how the heck does this not cause a segmentation
                // fault??
                float relu_sum = Relu(sum + bias.data[f][0][0][0]);
                // relu_sum += bias.data[f];
                if (0)
                {
                    fprintf(log_file, "\n");
                    fprintf(log_file, "relu sum: %.6f, sum: %.6f, bias: %.6f\n", relu_sum, sum, bias.data[0][0][0][f]);
                }
                // output->data[f * output_height * output_width + h * output_width + w] = relu_sum;
                // output->data[f * output->shape[3] + c * output->shape[2] + h * output_height + w] = relu_sum;
                // output->data[f * output->shape[1] * output->shape[2] * output->shape[3] +
                //              c * output->shape[1] * output->shape[2] +
                //              h * output->shape[2] + w] = relu_sum;
                // output->data[f * output_height * output_width * output->shape[2] + h * output_width + w] = relu_sum;
                // fprintf(log_file, "output shape: %d %d %d %d\n", output->shape[0], output->shape[1],
                // output->shape[2], output->shape[3]); fprintf(log_file, "output: %zd %zd %zd\n", f, w, h); if
                // (!output->data[0][0][0][0])
                // {
                //     perror("AAAAAAAAAAAAAAAAAAAHHHHHHHHHHHHHHHHHHHHHHH");
                // }
                output->data[0][f][w][h] = relu_sum;
                if (flag_counter < flag_limit)
                {
                    DebugConv(input.data, kernel.data, bias.data[0][0][0], input.shape[1], input.shape[3],
                              input.shape[2], 3, 3, f, w, h);
                    flag_counter++;
                }
            }
        }
    }
    output->type = input.type;
    // VisualiseTensor("saved conv output", *output);
    PrintShape("saved conv output", *output);
}

// Pooling process will generally look similar to a convolutional kernel sliding through the input,
// however the "kernel" or just window in this case has no inherit modifiers, the output will simply
// receive the largest value (in this case) from the input per window position
// allows the following convolution layers to extract spacial features on a larger scale
void MaxPooling2d(Tensor input, Tensor *output, int window_size, int stride)
{
    fprintf(log_file, "\n|| POOLING\n");
    // VisualiseTensor("pool input", input);
    PrintShape("input", input);
    size_t output_height = (input.shape[3] - window_size) / stride + 1;
    size_t output_width = (input.shape[2] - window_size) / stride + 1;
    fprintf(log_file, "output_height: %zd output_width: %zd\n", output_height, output_width);
    fprintf(log_file, "repairing pool output\n");
    RepairOutputMD(output, input.shape[0], input.shape[1], output_width, output_height);
    // PrintShape("repaired output", *output);
    for (size_t f = 0; f < output->shape[0]; f++)
    {
        // if (output->shape[1] != 1 || input.shape[1] != 1)
        // { // the only time it should'nt be 1 is when receiving the original input.
        //     fprintf(log_file, "X Error: channel shape in pooling layer was %i, but expected: 1\n", output->shape[2]);
        // }
        for (size_t c = 0; c < output->shape[1]; c++)
        {
            for (size_t w = 0; w < output_width; w++)
            {
                for (size_t h = 0; h < output_height; h++)
                {
                    float max_val = -FLT_MAX;
                    for (size_t kw = 0; kw < window_size; kw++)
                    {
                        for (size_t kh = 0; kh < window_size; kh++)
                        {
                            // fprintf(log_file, "variables h: %d w: %d kh: %d kw: %d\n", h, w, kh, kw);
                            // size_t col = w * stride + kw;
                            // size_t row = h * stride + kh;
                            // float val = input.data[row * input.shape[1] + col];
                            // size_t input_index = f * input.shape[0] * input.shape[1] + row * input.shape[1] + col;
                            // float val = input.data[0][f][col][row];
                            float val = input.data[0][c][w * stride + kw][h * stride + kh];

                            if (h == 0 && w < 20)
                            {
                                // fprintf(log_file, "m: %f v: %f", max_val, val);
                            }
                            if (val > max_val)
                            {
                                max_val = val;
                            }
                        }
                    }
                    // size_t output_index = f * output->shape[2] * output_height * output_width + h * output_width + w;
                    size_t output_index = c * output_height * output_width + h * output_width + w;
                    output->data[f][c][w][h] = max_val;
                    if (w < 2)
                        DebugPooling(input.data, input.shape[2], input.shape[0], input.shape[1], window_size, stride, c,
                                     w, h);
                }
            }
        }
    }

    // output->num_elements = output_height * output_width * input.shape[2] * input.shape[3];
    output->type = input.type;
    PrintShape("saved output", *output);
    // VisualiseTensor("saved pooling", *output);
}

// Flatten layer is only intented to convert a multidimensional array into a 1d array
void Flatten2d(Tensor input, Tensor *output)
{
    fprintf(log_file, "\n|| FLATTENING\n");
    PrintShape("flattening input", input);
    RepairOutputMD(output, 1, 1, 1, input.num_elements);

    // for (size_t f = 0; f < input.shape[0]; f++)//should be 1
    // {
    //     for (size_t c = 0; c < input.shape[1]; c++)
    //     {
    //         for (size_t w = 0; w < input.shape[2]; w++)
    //         {
    //             for (size_t h = 0; h < input.shape[3]; h++)
    //             {
    //                 // size_t output_index = f * input.shape[0] * input.shape[1] * input.shape[2] * input.shape[3] +
    //                 c *
    //                 // input.shape[1] * input.shape[2] * input.shape[3] + w * input.shape[2] + h;
    //                 size_t output_index = f * input.shape[1] * input.shape[2] * input.shape[3] +
    //                                       c * input.shape[2] * input.shape[3] + w * input.shape[3] + h;
    //                 output->data[0][0][0][output_index] = input.data[f][c][w][h];
    //             }
    //         }
    //     }
    // }
    size_t output_index = 0;
    for (size_t f = 0; f < input.shape[0]; f++) // should be 1
    {
        for (size_t w = 0; w < input.shape[2]; w++)
        {
            for (size_t h = 0; h < input.shape[3]; h++)
            {
                for (size_t c = 0; c < input.shape[1]; c++)
                {
                    // size_t output_index = f * input.shape[0] * input.shape[1] * input.shape[2] * input.shape[3] + c *
                    // input.shape[1] * input.shape[2] * input.shape[3] + w * input.shape[2] + h;
                    // size_t output_index = f * input.shape[1] * input.shape[2] * input.shape[3] +
                    //                      c * input.shape[2] * input.shape[3] + w * input.shape[3] + h;

                    output->data[0][0][0][output_index++] = input.data[f][c][w][h];
                }
            }
        }
    }
    // output->num_elements = input.num_elements;
    output->type = input.type;
    PrintShape("flatten output", *output);
}

// the dense layer, or fully connected layer, requires a flattened input
// this layer is responsible for generating the output for the model, although it may not yet be readable, and require
// the softmax function. it essentially is meant to funnel results into a specific number of nodes, each of which are
// "fully connected" to each element of the input each node receives the values of the input and applies its unique
// weights and bias it, before summing the values as output
void DenseLayer(Tensor input, Tensor *output, Tensor weights, Tensor biases, int final_layer)
{
    fprintf(log_file, "\n|| DENSING\n");
    RepairOutputMD(output, 1, 1, 1, biases.num_elements);
    PrintShape("dense input", input);
    // PrintShape("weights", weights);
    fprintf(log_file, "dense weights shape: [%d, %d, %d, %d]", weights.shape[0], weights.shape[1], weights.shape[2],
            weights.shape[3]);
    PrintShape("biases", biases);

    for (size_t i = 0; i < biases.num_elements; i++) // defines output size, should match weights.shape[3]
    {
        float sum = 0;
        for (size_t j = 0; j < input.num_elements; j++) // should match weights.shape[2]
        {
            //  sum += input.data[j * weights.shape[1] + k] * weights.data[i * weights.shape[0] + j];
            //   sum += input.data[j * weights.shape[0] + k] * weights.data[j * weights.shape[0] + k];
            // sum += input.data[j] * weights.data[i * weights.shape[0] + j];
            float a = input.data[0][0][0][j];
            float b = weights.data[j][i][0][0];
            sum += a * b;
        }
        // there shouldnt be any negative values received by the final layer so relu should be redundant
        sum += biases.data[0][0][0][i];
        output->data[0][0][0][i] = final_layer ? sum : Relu(sum);
        // output->data[0][0][0][i] = Relu(sum);
    }

    output->type = input.type;
    fprintf(log_file, "saved shape after dense: \n");
    PrintShape("dense output", *output);
}
