#include "cnn_layers.h"
#include "cnn_weights.h"
#include "cnn_util_functions.h"
#include <math.h>
#include <string.h>

// Relu activation function
// simply converts negative values to 0
float Relu(float x)
{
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
    //printf("softmaxing ");
    PrintShape("softmax input", input);
    // output->data[i] = exp(input.data[i]);
    float max_input = -FLT_MAX;
    for (int i = 0; i < input.num_elements; i++)
        if (input.data[0][0][0][i] > max_input)
            max_input = input.data[0][0][0][i];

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

// Convolutional layers extract spacial features from the input
// therefore they should not be fully connected to the previous layer
// the kernel is a small matrix window that will slide across the input tensor and
// multiply each value within the window with the overlaid or corresponding value from the input
// the output will receive the sum of these products per window slide
// in cases where stride is smaller than the kernel size, this will mean that the kernel positions will overlap
void ConvolutionalLayer2d(Tensor input, Tensor *output, Tensor kernel, Tensor bias, int stride, int padding)
{
    fprintf(log_file, "\n|| CONVOLUTIONING\n");
    fflush(log_file);
    //printf("convolutioning ");
    PrintShape("input", input);
    PrintShape("kernel", kernel);
    int output_height = (input.shape[3] - kernel.shape[0] + (2 * padding)) / stride + 1;
    int output_width = (input.shape[2] - kernel.shape[1] + (2 * padding)) / stride + 1;
    fprintf(log_file, "applying %i padding\n", padding);
    //printf("applying %i padding\n", padding);

    Tensor pinput = ApplyPadding(input, padding, output_height, output_width);
    fprintf(log_file, "repairing output\n");
    RepairOutputMD(output, 1, kernel.shape[3], output_width, output_height);
    for (size_t f = 0; f < kernel.shape[3]; f++) // for each filter. defines output neurons quantity
    {
        for (size_t w = 0; w < output_width; w++) // consider converting to input based indexing
        {
            for (size_t h = 0; h < output_height; h++)
            {
                float sum = 0.0f;
                for (size_t c = 0; c < kernel.shape[2]; c++) // input channels represents the output of the previous layer
                {
                    for (size_t kh = 0; kh < kernel.shape[1]; kh++)
                    {
                        for (size_t kw = 0; kw < kernel.shape[0]; kw++)
                        {
                            float a = pinput.data[0][c][w * stride + kw][h * stride + kh];
                            float b = kernel.data[kw][kh][c][f];
                            sum += a * b;
                        }
                    }
                }
                float relu_sum = Relu(sum + bias.data[f][0][0][0]);
                if (0)
                {
                    fprintf(log_file, "\n");
                    fprintf(log_file, "relu sum: %.6f, sum: %.6f, bias: %.6f\n", relu_sum, sum, bias.data[0][0][0][f]);
                }
                output->data[0][f][w][h] = relu_sum;
                // if (flag_counter < flag_limit)
                // {
                //     DebugConv(input.data, kernel.data, bias.data[0][0][0], input.shape[1], input.shape[3],
                //               input.shape[2], 3, 3, f, w, h);
                //     flag_counter++;
                // }
            }
        }
    }
    FreeTensorData(&pinput);
    output->type = input.type;
    PrintShape("saved conv output", *output);
}

// Pooling process will generally look similar to a convolutional kernel sliding through the input,
// however the "kernel" or just window in this case has no inherit modifiers, the output will simply
// receive the largest value (in this case) from the input per window position
// allows the following convolution layers to extract spacial features on a larger scale
void MaxPooling2d(Tensor input, Tensor *output, int window_size, int stride, int padding)
{
    fprintf(log_file, "\n|| POOLING\n");
    fflush(log_file);
    //printf("pooling ");
    PrintShape("input", input);
    size_t output_height = (input.shape[3] - window_size + 2 * padding) / stride + 1;
    size_t output_width = (input.shape[2] - window_size + 2 * padding) / stride + 1;
    fprintf(log_file, "output_height: %zd output_width: %zd\n", output_height, output_width);
    Tensor pinput = ApplyPadding(input, padding, output_height, output_width);
    fprintf(log_file, "repairing pool output\n");
    RepairOutputMD(output, pinput.shape[0], pinput.shape[1], output_width, output_height);
    for (size_t f = 0; f < output->shape[0]; f++)
    {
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
                            float val = pinput.data[0][c][w * stride + kw][h * stride + kh];
                            if (val > max_val)
                            {
                                max_val = val;
                            }
                        }
                    }
                    size_t output_index = c * output_height * output_width + h * output_width + w;
                    output->data[f][c][w][h] = max_val;
                    if (w < 2)
                        DebugPooling(pinput.data, pinput.shape[2], pinput.shape[1], pinput.shape[0], window_size, stride, c,
                                     w, h);
                }
            }
        }
    }
    // FreeTensorData(&pinput);
    output->type = pinput.type;
    PrintShape("saved output", *output);
}

// Flatten layer is only intented to convert a multidimensional array into a 1d array
void Flatten2d(Tensor input, Tensor *output)
{
    fprintf(log_file, "\n|| FLATTENING\n");
    //printf("flattening ");
    PrintShape("flattening input", input);
    RepairOutputMD(output, 1, 1, 1, input.num_elements);

    size_t output_index = 0;
    for (size_t f = 0; f < input.shape[0]; f++) // should be 1
    {
        for (size_t w = 0; w < input.shape[2]; w++)
        {
            for (size_t h = 0; h < input.shape[3]; h++)
            {
                for (size_t c = 0; c < input.shape[1]; c++)
                {
                    output->data[0][0][0][output_index++] = input.data[f][c][w][h];
                }
            }
        }
    }
    output->type = input.type;
    PrintShape("flatten output", *output);
}

// the dense layer, or fully connected layer, requires a flattened input
// this layer is responsible for generating the output for the model, although it may not yet be readable, and require
// the softmax function. it essentially is meant to funnel results into a specific number of nodes, each of which are
// "fully connected" to each element of the input each node receives the values of the input and applies its unique
// weights and bias it, before summing the values as output
void DenseLayer(Tensor input, Tensor *output, Tensor weights, Tensor biases, char* activation)
{
    fprintf(log_file, "\n|| DENSING\n");
    fflush(log_file);
    //printf("densing ");
    RepairOutputMD(output, 1, 1, 1, biases.num_elements);
    PrintShape("dense input", input);
    // PrintShape("weights", weights);
    fprintf(log_file, "dense weights shape: [%d, %d, %d, %d]", weights.shape[0], weights.shape[1], weights.shape[2],
            weights.shape[3]);
    PrintShape("biases", biases);

    // printf("dense shapes: input.num_elements: %d, input.shape[3]: %d, biases.num_elements: %d, bias.shape[3]: %d\n",
        //    input.num_elements, input.shape[3], biases.num_elements, biases.shape[3]);
    for (size_t i = 0; i < biases.num_elements; i++) // defines output size, should match weights.shape[3]
    {
        float sum = 0;
        for (size_t j = 0; j < input.num_elements; j++) // should match weights.shape[2]
        {
            float a = input.data[0][0][0][j];
            float b = weights.data[j][i][0][0];
            sum += a * b;
        }
        // sum += biases.data[0][0][0][i];
        sum += biases.data[i][0][0][0];
        output->data[0][0][0][i] = (strcmp(activation, "relu") == 0) ? Relu(sum) : sum;
        // there shouldnt be any negative values received by the final layer so relu should be redundant
    }

    output->type = input.type;
    fprintf(log_file, "saved shape after dense: \n");
    PrintShape("dense output", *output);
}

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
                if (c < channel_limit)
                    fprintf(log_file, "%6.6f ", val);
            }
            if (c < channel_limit)
                fprintf(log_file, "\n");
        }

        if (c < channel_limit)
            fprintf(log_file, "Kernel weights:\n");
        for (int ky = 0; ky < kernel_height; ky++)
        {
            for (int kx = 0; kx < kernel_width; kx++)
            {
                float kval = kernel[ky][kx][c][filter_index];
                if (c < channel_limit)
                    fprintf(log_file, "%6.6f ", kval);
            }
            if (c < channel_limit)
                fprintf(log_file, "\n");
        }

        if (c < channel_limit)
            fprintf(log_file, "Dot product steps:\n");
        for (int ky = 0; ky < kernel_height; ky++)
        {
            for (int kx = 0; kx < kernel_width; kx++)
            {
                int in_y = out_y + ky;
                int in_x = out_x + kx;
                float val = input[batch_index][c][in_y][in_x];
                float kval = kernel[ky][kx][c][filter_index];
                if (c < channel_limit)
                    fprintf(log_file, "%6.6f * %6.6f = %6.6f\n", val, kval, val * kval);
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
