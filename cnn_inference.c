#include "cnn_inference.h"
#include "cnn_layers.h"
#include "cnn_weights.h"
#include "cnn_util_functions.h"
#include <stdio.h>
#include <stdlib.h>

void PrintResults(Tensor results)
{
    for (int i = 0; i < CIFAR10_CLASSES; i++)
    {
        fprintf(output_file, "%d: %.9f", i, results.data[0][0][0][i]);
    }
    fprintf(output_file, "\n");
}

void AssignResults(Tensor t, int index)
{
    Prediction p;
    p.label = t.type;
    p.index = index;
    float max = -__FLT_MAX__;
    for (size_t i = 0; i < 10; i++)
    {
        p.predictions[i] = t.data[0][0][0][i];
        if (p.predictions[i] > max)
        {
            max = p.predictions[i];
            p.predicted = i;
            fprintf(log_file, "index %i, max prediction: %f\n", index, max);
        }
    }
    c_outputs[index] = p;
    if (!c_outputs_initialised)
    {
        c_outputs_initialised = 1;
    }
}

void RunInference(Tensor input_signal, int batch_index)
{
    printf("\n inference %i ", batch_index);
    ConvolutionalLayer2d(input_signal, &layer_output1, conv2d_kernels[0], conv2d_biases[0], CONV_STEP, CalculateSamePadding(input_signal.shape[3], conv2d_kernels[0].shape[0], CONV_STEP));
    MaxPooling2d(layer_output1, &layer_output2, POOL_SIZE, POOL_STEP, POOL_PADDING);
    ConvolutionalLayer2d(layer_output2, &layer_output1, conv2d_kernels[1], conv2d_biases[1], CONV_STEP, CalculateSamePadding(layer_output2.shape[3], conv2d_kernels[1].shape[0], CONV_STEP));
    MaxPooling2d(layer_output1, &layer_output2, POOL_SIZE, POOL_STEP, POOL_PADDING);
    ConvolutionalLayer2d(layer_output2, &layer_output1, conv2d_kernels[2], conv2d_biases[2], CONV_STEP, CalculateSamePadding(layer_output2.shape[3], conv2d_kernels[2].shape[0], CONV_STEP));

    Flatten2d(layer_output1, &layer_output2);
    DenseLayer(layer_output2, &layer_output1, dense_weights[0], dense_biases[0], 0);
    DenseLayer(layer_output1, &layer_output2, dense_weights[1], dense_biases[1], 1);
    SoftMax(layer_output2, &layer_output1);

    AssignResults(layer_output1, batch_index);
    PrintResults(layer_output1);

    FreeTensorData(&layer_output1);
    FreeTensorData(&layer_output2);
}