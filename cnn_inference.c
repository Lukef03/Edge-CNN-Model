#include "cnn_inference.h"
#include "cnn_layers.h"
#include "cnn_weights.h"
#include <stdio.h>
#include <stdlib.h>

void PrintLayerData(Tensor t)
{
    printf("printing layer data t:\n");
    printf("num elements: %d\n", t.num_elements);
    printf("shape: %d %d %d %d\n", t.shape[0], t.shape[1], t.shape[2], t.shape[3]);
    printf("type: %d\n", t.type);
    printf("data: ");
    int flag_counter = 0;
    for (size_t f = 0; f < t.shape[0]; f++)
    {
        for (size_t c = 0; c < t.shape[1]; c++)
        {
            for (size_t w = 0; w < t.shape[2]; w++)
            {
                for (size_t h = 0; h < t.shape[3]; h++)
                {
                    if (flag_counter < 20)
                    {
                        printf(t.data[f][c][w][h] == 0 ? "0 " : "%.6f ", t.data[f][c][w][h]);
                        flag_counter++;
                    }
                    else
                    {
                        printf("\n");
                        return;
                    }
                }
                printf("\n");
            }
            printf("\n");
        }
        printf("\n");
    }
    printf("\n");

    fflush(stdout);
}

void PrintResults(Tensor results)
{
    for (int i = 0; i < CIFAR10_CLASSES; i++)
    {
        fprintf(output_file, "%d: %.9f", i, results.data[0][0][0][i]);
    }
    fprintf(output_file, "\n");
}

void FreeTensorData(Tensor *t)
{
    if (t->data != NULL)
    {
        for (size_t f = 0; f < t->shape[0]; f++)
        {
            for (size_t c = 0; c < t->shape[1]; c++)
            {
                for (size_t w = 0; w < t->shape[2]; w++)
                {
                    free(t->data[f][c][w]);
                    t->data[f][c][w] = NULL;
                }
                free(t->data[f][c]);
                t->data[f][c] = NULL;
            }
            free(t->data[f]);
            t->data[f] = NULL;
        }
        free(t->data);
        t->data = NULL;
    }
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
    if(!c_outputs_initialised){c_outputs_initialised = 1;}
}

void RunInference(Tensor input_signal, int batch_index)
{
    ConvolutionalLayer2d(input_signal, &conv2d_output, conv2d_kernels[0], conv2d_biases[0]);
    MaxPooling2d(conv2d_output, &pooled_output, POOL_SIZE, POOL_STEP);
    ConvolutionalLayer2d(pooled_output, &conv2d_output, conv2d_kernels[1], conv2d_biases[1]);
    MaxPooling2d(conv2d_output, &pooled_output, POOL_SIZE, POOL_STEP);
    ConvolutionalLayer2d(pooled_output, &conv2d_output, conv2d_kernels[2], conv2d_biases[2]);

    Flatten2d(conv2d_output, &flatten_output);
    DenseLayer(flatten_output, &dense_output, dense_weights[0], dense_biases[0], 0);
    DenseLayer(dense_output, &dense_output2, dense_weights[1], dense_biases[1], 1);
    SoftMax(dense_output2, &softmax_output);

    AssignResults(softmax_output, batch_index);

    PrintResults(softmax_output);
    FreeTensorData(&conv2d_output);
    FreeTensorData(&pooled_output);
    FreeTensorData(&flatten_output);
    FreeTensorData(&dense_output);
    FreeTensorData(&dense_output2);
    FreeTensorData(&softmax_output);

    // ConvolutionalLayer2d(input_signal, &layer_output1, conv2d_kernels[0], conv2d_biases[0]);
    // MaxPooling2d(layer_output1, &layer_output2, POOL_SIZE, POOL_STEP);
    // ConvolutionalLayer2d(layer_output2, &layer_output1, conv2d_kernels[1], conv2d_biases[1]);
    // MaxPooling2d(layer_output1, &layer_output2, POOL_SIZE, POOL_STEP);
    // ConvolutionalLayer2d(layer_output2, &layer_output1, conv2d_kernels[2], conv2d_biases[2]);

    // Flatten2d(layer_output1, &layer_output2);
    // DenseLayer(layer_output2, &layer_output1, dense_weights[0], dense_biases[0], 0);
    // DenseLayer(layer_output1, &layer_output2, dense_weights[1], dense_biases[1], 1);
    // SoftMax(layer_output2, &layer_output1);

    // AssignResults(layer_output1, batch_index);
    // PrintResults(layer_output1);

    // FreeTensorData(&layer_output1);
    // FreeTensorData(&layer_output2);
    // FreeTensorData(&input_signal);
}