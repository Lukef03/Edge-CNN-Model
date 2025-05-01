#include "cnn_inference.h"
#include "cnn_weights.h"
#include "jsmn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOKENS 122653
// #define BATCH_SIZE 100

// Tensor *images;

char *read_file(const char *filename)
{
    FILE *file = fopen(filename, "rb");
    if (!file)
    {
        printf("Error: Cannot open file %s\n", filename);
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);

    char *data = (char *)malloc(length + 1);
    if (!data)
    {
        printf("Error: Memory allocation failed.\n");
        fclose(file);
        return NULL;
    }

    fread(data, 1, length, file);
    data[length] = '\0';
    fclose(file);
    return data;
}

int extract_shape(const char *json, jsmntok_t *tokens, int index, int *shape)
{
    int num_dims = tokens[index].size;
    if (num_dims <= 0)
    {
        printf("Error: Invalid shape size: %d\n", num_dims);
        return 0;
    }

    for (int i = 0; i < num_dims; i++)
    {
        // shape[3 - i] = atoi(json + tokens[index + 1 + i].start); // read shape backwards
        shape[i] = atoi(json + tokens[index + 1 + i].start);
        // printf("shape[%d]: %d\n", i, shape[i]);
    }
    return num_dims;
}

float ****extract_data(const char *json, jsmntok_t *tokens, int index, int num_elements, int *shape, int isWeights)
{
    // float *data = (float *)malloc(num_elements * sizeof(float));
    //  if (!data)
    //  {
    //      printf("Error: Memory allocation failed for tensor data.\n");
    //      return NULL;
    //  }
    // printf(" extracting num_elements: %i, shape: [%i, %i, %i, %i]\n", num_elements, shape[0], shape[1], shape[2],
    // shape[3]);
    fflush(stdout);
    float ****data = calloc(shape[0], sizeof(float ***));
    if (!data)
    {
        perror("JED Error: Memory allocation failed for output.data");
        // error catch may be incomplete. do i need to free previously successful allcoations?
        return NULL;
    }
    for (size_t f = 0; f < shape[0]; f++)
    {
        data[f] = calloc(shape[1], sizeof(float **));
        if (!data[f])
        {
            perror("JED Error: Memory allocation failed for output.data[i]");
            return NULL;
        }
        for (size_t c = 0; c < shape[1]; c++)
        {
            data[f][c] = calloc(shape[2], sizeof(float *));
            if (!data[f][c])
            {
                perror("JED Error: Memory allocation failed for output.data[i][j]");
                return NULL;
            }
            for (size_t w = 0; w < shape[2]; w++)
            {
                data[f][c][w] = calloc(shape[3], sizeof(float));
                if (!data[f][c][w])
                {
                    perror("JED Error: Memory allocation failed for output.data[i][j][k]");
                    return NULL;
                }
            }
        }
    }

    
    for (size_t f = 0; f < shape[0]; f++)
    {
        for (size_t c = 0; c < shape[1]; c++)
        {
            for (size_t w = 0; w < shape[2]; w++)
            {
                for (size_t h = 0; h < shape[3]; h++)
                {
                    // data[f][c][w][h] = (isWeights) ? atof(json + tokens[index + 1 + h * shape[2] * shape[1] *
                    // shape[0] + w * shape[1] * shape[0] + c * shape[0] + f].start) : atof(json + tokens[index + 1 + f
                    // * shape[1] * shape[2] * shape[3] + c * shape[2] * shape[3] + w * shape[3] + h);
                    // data[f][c][w][h] = atof(json + tokens[index + 1 + f * shape[1] * shape[2] * shape[3] + c *
                    // shape[2] * shape[3] + w * shape[3] + h].start);
                    data[f][c][w][h] = atof(json + tokens[index + 1 + f * shape[1] * shape[2] * shape[3] +
                                                          c * shape[2] * shape[3] + w * shape[3] + h]
                                                       .start);
                }
            }
        }
        //}
    }

    // for (int i = 0; i < num_elements; i++)
    // {
    //     data[i] = atof(json + tokens[index + 1 + i].start);
    // }
    return data;
}

int get_layer_index(const char *key)
{
    int index = 0;
    const char *ptr = key;
    while ((ptr = strstr(ptr, "_")) != NULL)
    {
        ptr++;
        if (*ptr >= '0' && *ptr <= '9')
        {
            char num_str[10] = {0};
            int i = 0;
            while (*ptr >= '0' && *ptr <= '9' && i < 9)
            {
                num_str[i++] = *ptr++;
            }
            num_str[i] = '\0';

            if (*ptr == '_' || strstr(ptr, "_weights") || strstr(ptr, "_biases"))
            {
                index = atoi(num_str);
                break;
            }
        }
    }
    return index;
}

void parse_json(const char *json_str)
{
    jsmn_parser parser;
    jsmntok_t *tokens = malloc(MAX_TOKENS * sizeof(jsmntok_t));
    if (!tokens)
    {
        printf("Error: Memory allocation failed for tokens array.\n");
        return;
    }
    jsmn_init(&parser);

    int token_count = jsmn_parse(&parser, json_str, strlen(json_str), tokens, MAX_TOKENS);
    // printf("Token count: %d\n", token_count);
    fflush(stdout);
    if (token_count < 0)
    {
        printf("Error: Failed to parse JSON. Error code: %d\n", token_count);
        return;
    }

    for (int i = 1; i < token_count; i++)
    {
        if (tokens[i].type == JSMN_STRING)
        {
            char key[100] = {0};
            strncpy(key, json_str + tokens[i].start, tokens[i].end - tokens[i].start);
            key[tokens[i].end - tokens[i].start] = '\0';

            if (strstr(key, "_weights") || strstr(key, "_biases"))
            {
                // printf("Found: %s\n", key);
                // printf("next token: %.*s\n", 150, json_str + tokens[i + 3].start);

                int shape[4] = {1, 1, 1, 1};
                int num_dims = extract_shape(json_str, tokens, i + 3, shape);
                // printf("num_dims: %i, shape:[%i, %i, %i, %i], i + 3: %i", num_dims, shape[0], shape[1], shape[2],
                // shape[3], i + 3); printf("  Num dims: %d\n", num_dims);
                int num_elements = shape[0] * shape[1] * shape[2] * shape[3];
                if (num_elements == 0 || num_elements == 1)
                {
                    perror("num_elements should not be 0 or 1");
                    return;
                }

                Tensor tensor;
                tensor.num_elements = num_elements;
                memcpy(tensor.shape, shape, sizeof(shape));
                tensor.type = -1;
                tensor.data = extract_data(json_str, tokens, i + 5 + num_dims, num_elements, tensor.shape,
                                           strstr(key, "_weights") ? 1 : 0);
                if (!tensor.data)
                {
                    printf("Error: Failed to allocate memory for %s\n", key);
                    continue;
                }

                int layer_idx = get_layer_index(key);
                if (strstr(key, "conv2d"))
                {
                    if (strstr(key, "_weights"))
                    {
                        conv2d_kernels[layer_idx] = tensor;
                        // printf("Assigned conv2d_kernels[%d]: First element = %.3f\n", layer_idx,
                        // conv2d_kernels[layer_idx].data[0]);
                    }
                    else if (strstr(key, "_biases"))
                    {
                        conv2d_biases[layer_idx] = tensor;
                        // printf("Assigned conv2d_biases[%d]: First element = %.3f\n", layer_idx,
                        // conv2d_biases[layer_idx].data[0]);
                    }
                }
                else if (strstr(key, "dense"))
                {
                    if (strstr(key, "_weights"))
                    {
                        dense_weights[layer_idx] = tensor;
                        // printf("Assigned dense_weights[%d]: First element = %.3f\n", layer_idx,
                        // dense_weights[layer_idx].data[0]);
                    }
                    else if (strstr(key, "_biases"))
                    {
                        dense_biases[layer_idx] = tensor;
                        // printf("Assigned dense_biases[%d]: First element = %.3f\n", layer_idx,
                        // dense_biases[layer_idx].data[0]);
                    }
                }
                // free(tensor.data);
                i += num_dims + num_elements + 4;
            }
        }
    }
    free(tokens);
    tokens = NULL;
}

Tensor ReadCIFAR10Binary(const char *filename, const size_t index) // restructure to only read 1 image at a time
{
    // from https://www.cs.toronto.edu/~kriz/cifar.html
    // the first byte is the label of the first image, which is a number in the range 0-9
    // The next 3072 bytes are the values of the pixels of the image
    // The first 1024 bytes are the red channel values, the next 1024 the green, and the final 1024 the blue.
    // The values are stored in row-major order, so the first 32 bytes are the red channel values of the first row of
    // the image. Each file contains 10000 such 3073-byte "rows" of images, although there is nothing delimiting the
    // rows. Therefore each file should be exactly 30730000 bytes long.
    FILE *fptr = fopen(filename, "rb");
    if (!fptr)
    {
        perror("Error: Cannot open file");
        Tensor empty_tensor = {0};
        return empty_tensor;
    }

    const size_t image_length = 3073;
    char buffer[3073];

    fseek(fptr, index * image_length, 0);
    if (fread(buffer, image_length, 1, fptr) != 1)
    {
        perror("Error reading file");
        fclose(fptr);
        Tensor empty_tensor = {0};
        return empty_tensor;
    }

    fclose(fptr);

    Tensor image;
    image.num_elements = 3072;
    image.shape[0] = 1;
    image.shape[1] = 3;
    image.shape[2] = 32;
    image.shape[3] = 32;
    image.type = (int)buffer[0];
    // image.data = (float *)malloc(3072 * sizeof(float));

    image.data = calloc(image.shape[0], sizeof(float ***));
    if (!image.data)
    {
        perror("J Error: Memory allocation failed for output.data");
        // error catch may be incomplete. do i need to free previously successful allcoations?
        Tensor empty_tensor = {0};
        return empty_tensor;
    }
    for (size_t i = 0; i < image.shape[0]; i++)
    {
        image.data[i] = calloc(image.shape[1], sizeof(float **));
        if (!image.data[i])
        {
            perror("J Error: Memory allocation failed for output.data[i]");
            Tensor empty_tensor = {0};
            return empty_tensor;
        }
        for (size_t j = 0; j < image.shape[1]; j++)
        {
            image.data[i][j] = calloc(image.shape[2], sizeof(float *));
            if (!image.data[i][j])
            {
                perror("J Error: Memory allocation failed for output.data[i][j]");
                Tensor empty_tensor = {0};
                return empty_tensor;
            }
            for (size_t k = 0; k < image.shape[2]; k++)
            {
                image.data[i][j][k] = calloc(image.shape[3], sizeof(float));
                if (!image.data[i][j][k])
                {
                    perror("J Error: Memory allocation failed for output.data[i][j][k]");
                    Tensor empty_tensor = {0};
                    return empty_tensor;
                }
            }
        }
    }

    if (!image.data)
    {
        perror("Error: Memory allocation failed for image data");
        Tensor empty_tensor = {0};
        return empty_tensor;
    }

    for (size_t f = 0; f < image.shape[0]; f++)
    {
        for (size_t c = 0; c < image.shape[1]; c++)
        {
            for (size_t w = 0; w < image.shape[2]; w++)
            {
                for (size_t h = 0; h < image.shape[3]; h++)
                {
                    image.data[f][c][w][h] =
                        (float)((
                            unsigned char)buffer[c * image.shape[2] * image.shape[3] + w * image.shape[3] + h + 1]) /
                        255.0;
                }
            }
        }
    }

    return image;
}

// assumes and requires that the tensorflow model has run and there is valid data to read and compare.
void CompareResults()
{
    char *tf_data = read_file("tf_predictions.json");
    if (!tf_data) return;

    jsmn_parser parser;
    jsmntok_t *tokens = malloc(MAX_TOKENS * sizeof(jsmntok_t));
    if (!tokens)
    {
        perror("Error: Memory allocation failed for tf tokens array");
        return;
    }

    jsmn_init(&parser);
    int token_count = jsmn_parse(&parser, tf_data, strlen(tf_data), tokens, MAX_TOKENS);
    if (token_count < 0)
    {
        perror("Error: Failed to parse JSON");
        return;
    }

    Prediction *tf_outputs = calloc(BATCH_SIZE, sizeof(Prediction));
    if (!tf_outputs)
    {
        perror("Error: Memory allocation failed for predictions");
        return;
    }

    int i = 0, pred_index = 0;
    while (i < token_count && pred_index < BATCH_SIZE)
    {
        if (tokens[i].type == JSMN_OBJECT)
        {
            Prediction p = {0};
            int obj_size = tokens[i].size;
            i++; // Go to first key inside object
            float max = -__FLT_MAX__;
            for (int j = 0; j < obj_size; j++)
            {
                jsmntok_t key = tokens[i++];
                char key_str[32] = {0};
                strncpy(key_str, tf_data + key.start, key.end - key.start);
                key_str[key.end - key.start] = '\0';

                if (strcmp(key_str, "image_index") == 0)
                {
                    p.index = atoi(tf_data + tokens[i].start);
                    i++;
                }
                else if (strcmp(key_str, "true_label") == 0)
                {
                    p.label = atoi(tf_data + tokens[i].start);
                    i++;
                }
                else if (strcmp(key_str, "predictions") == 0)
                {
                    i++;
                    int num_preds = tokens[i + 1].size;
                    //printf("num_preds: %i\n", num_preds);
                    for (int k = 0; k < 10; k++)
                    {
                        p.predictions[k] = atof(tf_data + tokens[i + k].start);
                        if (p.predictions[k] > max)
                        {
                           // printf("k: %i\n", k);
                            max = p.predictions[k];
                            p.predicted = k;
                        }
                    }
                    i += num_preds;
                }
            }

            tf_outputs[pred_index++] = p;
        }
        else
        {
            i++;
        }
    }

    // for (size_t i = 0; i < BATCH_SIZE; i++)
    // {
    //     fprintf(log_file, "Image %d - True Label: %d\n", tf_outputs[i].index, tf_outputs[i].label);
    //     for (int j = 0; j < 10; j++)
    //     {
    //         fprintf(log_file, "  Class %d: %.15f\n", j, tf_outputs[i].predictions[j]);
    //     }
    // }

    // compare results
    int different_prediction_counter = 0;
    float average_prediction_difference = 0;
    int a_p_d_counter = 0;
    float highest_prediction_difference = -__FLT_MAX__;
    float lowest_prediction_difference = __FLT_MAX__;
    for (size_t i = 0; i < BATCH_SIZE; i++)
    {
        if (c_outputs[i].predicted != tf_outputs[i].predicted)
        {
            different_prediction_counter++;
            printf("discrepency at input %zi. actual: %i %i\n", i, c_outputs[i].label, tf_outputs[i].label);
            printf("c model: %i, certainty: %f\n", c_outputs[i].predicted, c_outputs[i].predictions[c_outputs[i].predicted]);
            printf("tf model: %i, certainty: %f\n", tf_outputs[i].predicted, tf_outputs[i].predictions[tf_outputs[i].predicted]);
        }
        //printf("i: %zi ", i);
        //printf("predicted: %i\n", c_outputs[i].predicted);
        fflush(stdout);
        float a = c_outputs[i].predictions[c_outputs[i].predicted];
        float b = tf_outputs[i].predictions[tf_outputs[i].predicted];
        //printf("a: %f, b: %f\n", a, b);

        float prediction_difference = a > b ? a - b : b - a;
        average_prediction_difference += prediction_difference;
        a_p_d_counter++;

        if (prediction_difference > highest_prediction_difference)
        {
            highest_prediction_difference = prediction_difference;
        }
        if (prediction_difference < lowest_prediction_difference)
        {
            lowest_prediction_difference = prediction_difference;
        }
    }
    average_prediction_difference /= a_p_d_counter;
    printf("batch size: %i\n", BATCH_SIZE);
    printf("disagreement rate: %f\n", different_prediction_counter / (float)BATCH_SIZE);
    printf("average prediction difference: %f\n", average_prediction_difference);
    printf("highest prediction difference: %f\n", highest_prediction_difference);
    printf("lowest prediction difference:  %f\n", lowest_prediction_difference);

    free(tf_outputs);
    tf_outputs = NULL;
    free(tokens);
    tokens = NULL;
    free(tf_data);
    tf_data = NULL;
}

void ExportData(){
    if (!c_outputs_initialised)
    {
        perror("X Error: c_outputs uninitialised");
        return;
    }

    FILE * fp = fopen("c_model_predictions.json", "w");
    if(!fp){
        perror("failed to open file");
        return;
    }
    fprintf(fp, "[\n");
    for (size_t i = 0; i < BATCH_SIZE; i++)
    {
        fprintf(fp, "  {\n");
        fprintf(fp, "    \"image_index\": %zi,\n", i);
        fprintf(fp, "    \"true_label\": %i,\n", c_outputs[i].label);
        fprintf(fp, "    \"predictions\": [\n");
        for (size_t j = 0; j < CIFAR10_CLASSES; j++)
        {
            fprintf(fp, "       \"%.15f\"%s\n", c_outputs[i].predictions[j], (j < CIFAR10_CLASSES - 1) ? "," : "");
        }
        fprintf(fp, "    ]\n");
        fprintf(fp, "  }%s\n", (i < BATCH_SIZE - 1) ? "," : "");
    }
    fprintf(fp, "]\n");
    fclose(fp);
}

int main()
{
    // printf("maining\n");
    fflush(stdout);
    char *json_data = read_file("model_weights.json");
    // printf("json_data length: %ld\n", strlen(json_data));
    if (!json_data)
    {
        perror("read operation on json file failed");
        return 1;
    }
    parse_json(json_data);
    free(json_data);
    json_data = NULL;

    log_file = fopen("debug_log.log", "w");
    output_file = fopen("output_predictions.log", "w");

    Tensor image;
    c_outputs_initialised = 0;
    if (0)
    {
        size_t image_index = 4;
        image = ReadCIFAR10Binary("test_batch.bin", image_index);
        RunInference(image, image_index);
        free(image.data);
        image.data = NULL;
    }
    else
    {
        for (size_t i = 0; i < BATCH_SIZE; i++)
        {
            image = ReadCIFAR10Binary("test_batch.bin", i);
            RunInference(image, i);
            free(image.data);
            image.data = NULL;
        }
    }

    ExportData();

    fclose(log_file);
    fclose(output_file);

    return 0;
}
