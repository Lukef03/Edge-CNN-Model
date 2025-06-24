#include "cnn_inference.h"
#include "cnn_layers.h"
#include "cnn_weights.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    fprintf(log_file, "created prediction instance with label: %i, index: %i, predicted: %i", p.label, p.index, p.predicted);
    c_outputs[index] = p;
    if (!c_outputs_initialised)
    {
        c_outputs_initialised = 1;
    }
}

void RunInference(Tensor input_signal, int batch_index)
{
    printf("\n inference %i\n", batch_index);
    Tensor layer_input = input_signal;
    Tensor layer_output = {0};
    for (size_t i = 0; i < layer_count; i++)
    {
        layer_output.data = NULL;
        printf("layer %zu: %s", i, model_layers[i].configs.name);
        layer_output.data = NULL;
        if (strstr(model_layers[i].configs.name, "conv2d"))
        {
            int stride = model_layers[i].configs.strides;
            int padding = (strcmp(model_layers[i].configs.padding, "same") == 0) ? CalculateSamePadding(input_signal.shape[3], model_layers[i].weights.shape[0], stride) : 0;
            printf(" | with stride: %i, padding: %i, read in padding: %s\n", stride, padding, model_layers[i].configs.padding);
            ConvolutionalLayer2d(layer_input, &layer_output, model_layers[i].weights, model_layers[i].biases, stride, padding);
        }
        else if (strstr(model_layers[i].configs.name, "max_pooling2d"))
        {
            int window_size = model_layers[i].configs.pool_size;
            int stride = model_layers[i].configs.strides ? model_layers[i].configs.strides : window_size;
            int padding = (strcmp(model_layers[i].configs.padding, "same") == 0) ? CalculateSamePadding(layer_input.shape[3], window_size, stride) : 0;
            printf(" | with window size: %i, stride: %i, padding: %i\n", window_size, stride, padding);
            MaxPooling2d(layer_input, &layer_output, window_size, stride, padding);
        }
        else if (strstr(model_layers[i].configs.name, "flatten"))
        {
            printf(" flatten\n");
            Flatten2d(layer_input, &layer_output);
        }
        else if (strstr(model_layers[i].configs.name, "dense"))
        {
            printf(" dense\n");
            DenseLayer(layer_input, &layer_output, model_layers[i].weights, model_layers[i].biases, model_layers[i].configs.activation);
        }
        else
        {
            fprintf(log_file, "Unknown layer type: %s\n", model_layers[i].configs.name);
            continue;
        }
        FreeTensorData(&layer_input);
        // layer_input = layer_output;
        memcpy(&layer_input, &layer_output, sizeof(Tensor));
    }
    layer_output.data = NULL;
    layer_output.data = NULL;

    SoftMax(layer_input, &layer_output);

    AssignResults(layer_output, batch_index);
    PrintResults(layer_output);

    FreeTensorData(&layer_input);
    FreeTensorData(&layer_output);
}