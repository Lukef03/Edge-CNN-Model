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
        fflush(stderr);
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
            fflush(stderr);
            output->num_elements = 0;
            return;
        }
        for (size_t j = 0; j < num_channels; j++)
        {
            output->data[i][j] = calloc(output_width, sizeof(float *));
            if (!output->data[i][j])
            {
                perror("X Error: Memory allocation failed for output.data[i][j]\n");
                fflush(stderr);
                output->num_elements = 0;
                return;
            }
            for (size_t k = 0; k < output_width; k++)
            {
                output->data[i][j][k] = calloc(output_height, sizeof(float));
                if (!output->data[i][j][k])
                {
                    perror("X Error: Memory allocation failed for output.data[i][j][k]\n");
                    fflush(stderr);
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

Tensor ApplyPadding(Tensor t, int padding, int output_height, int output_width)
{
    if (padding == 0) return t;
    Tensor PaddedTensor;
    PaddedTensor.type = t.type;
    PaddedTensor.shape[0] = t.shape[0];
    PaddedTensor.shape[1] = t.shape[1];
    PaddedTensor.shape[2] = t.shape[2] + 2 * padding;
    PaddedTensor.shape[3] = t.shape[3] + 2 * padding;
    PaddedTensor.num_elements = PaddedTensor.shape[0] * PaddedTensor.shape[1] * PaddedTensor.shape[2] * PaddedTensor.shape[3];
    //printf("padded tensor created with shape [%i, %i, %i, %i]", PaddedTensor.shape[0], PaddedTensor.shape[1], PaddedTensor.shape[2], PaddedTensor.shape[3]);
    PaddedTensor.data = calloc(PaddedTensor.shape[0], sizeof(float ***));
    if (!PaddedTensor.data)
    {
        perror("X Error: Memory allocation failed for padded.data 0\n");
        // error catch may be incomplete. do i need to free previously successful allcoations?
        PaddedTensor.num_elements = 0;
        return t;
    }
    for (size_t i = 0; i < PaddedTensor.shape[0]; i++)
    {
        PaddedTensor.data[i] = calloc(PaddedTensor.shape[1], sizeof(float **));
        if (!PaddedTensor.data[i])
        {
            perror("X Error: Memory allocation failed for padded.data[i]\n");
            PaddedTensor.num_elements = 0;
            return t;
        }
        for (size_t j = 0; j < PaddedTensor.shape[1]; j++)
        {
            PaddedTensor.data[i][j] = calloc(PaddedTensor.shape[2], sizeof(float *));
            if (!PaddedTensor.data[i][j])
            {
                perror("X Error: Memory allocation failed for padded.data[i][j]\n");
                PaddedTensor.num_elements = 0;
                return t;
            }
            for (size_t k = 0; k < PaddedTensor.shape[2]; k++)
            {
                PaddedTensor.data[i][j][k] = calloc(PaddedTensor.shape[3], sizeof(float));
                if (!PaddedTensor.data[i][j][k])
                {
                    perror("X Error: Memory allocation failed for padded.data[i][j][k]\n");
                    PaddedTensor.num_elements = 0;
                    return t;
                }
            }
        }
    }

    for (size_t i = 0; i < PaddedTensor.shape[0]; i++)
    {
        for (size_t j = 0; j < PaddedTensor.shape[1]; j++)
        {
            for (size_t k = padding; k < PaddedTensor.shape[2] - padding; k++)
            {
                for (size_t l = padding; l < PaddedTensor.shape[3] - padding; l++)
                {
                    PaddedTensor.data[i][j][k][l] = t.data[i][j][k - padding][l - padding];
                }
            }
        }
    }
    return PaddedTensor;
    // FreeTensorData(t);
    // *t = PaddedTensor;
}

int CalculateSamePadding(int input_size, int kernel_size, int stride)
{
    int output_size = (input_size + stride - 1) / stride;
    int total_padding = (output_size - 1) * stride + kernel_size - input_size;
    return total_padding / 2;
}
