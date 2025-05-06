#include "cnn_util_functions.h"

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

// meant to serve as a way to reuse output tensors and perform resizing formulas on the data array
void RepairOutputMD(Tensor *output, int num_filters, int num_channels, int output_width, int output_height)
{
    // if (output->data != NULL)
    // {

    //     // need tio free each dimension individually
    //     for (size_t i = 0; i < output->shape[0]; i++)
    //     {
    //         for (size_t j = 0; j < output->shape[1]; j++)
    //         {
    //             for (size_t k = 0; k < output->shape[2]; k++)
    //             {
    //                 if (output->data[i][j][k] != NULL)
    //                 {
    //                     free(output->data[i][j][k]);
    //                     output->data[i][j][k] = NULL;
    //                 }
    //             }
    //             if (output->data[i][j] != NULL)
    //             {
    //                 free(output->data[i][j]);
    //                 output->data[i][j] = NULL;
    //             }
    //         }
    //         if (output->data[i] != NULL)
    //         {
    //             free(output->data[i]);
    //             output->data[i] = NULL;
    //         }
    //     }
    //     if (output->data != NULL)
    //     {
    //         free(output->data);
    //         output->data = NULL;
    //     }
    // }

    FreeTensorData(output);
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