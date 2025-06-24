#include "cnn_inference.h"
#include "cnn_weights.h"
#include "jsmn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOKENS 320000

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
        shape[i] = atoi(json + tokens[index + 1 + i].start);
    }
    return num_dims;
}

float ****extract_data(const char *json, jsmntok_t *tokens, int index, int num_elements, int *shape)
{
    printf("extracting data from index %i, num_elements: %i, shape: [%d, %d, %d, %d]\n", index, num_elements,
        shape[0], shape[1], shape[2], shape[3]);
    float ****data = calloc(shape[0], sizeof(float ***));
    if (!data)
    {
        perror("JED Error: Memory allocation failed for output.data");
        fflush(stderr);
        // error catch may be incomplete. do i need to free previously successful allcoations?
        return NULL;
    }
    for (size_t f = 0; f < shape[0]; f++)
    {
        // printf("allocating data[%zu]\n", f);
        data[f] = calloc(shape[1], sizeof(float **));
        if (!data[f])
        {
            perror("JED Error: Memory allocation failed for output.data[i]");
            fflush(stderr);
            return NULL;
        }
        for (size_t c = 0; c < shape[1]; c++)
        {
            // printf("allocating data[%zu][%zu]\n", f, c);
            data[f][c] = calloc(shape[2], sizeof(float *));
            if (!data[f][c])
            {
                perror("JED Error: Memory allocation failed for output.data[i][j]");
                fflush(stderr);
                return NULL;
            }
            for (size_t w = 0; w < shape[2]; w++)
            {
                // printf("allocating data[%zu][%zu][%zu]\n", f, c, w);
                data[f][c][w] = calloc(shape[3], sizeof(float));
                if (!data[f][c][w])
                {
                    perror("JED Error: Memory allocation failed for output.data[i][j][k]");
                    fflush(stderr);
                    return NULL;
                }
            }
        }
    }
    printf("successfully allocated extract data array\n");
    fflush(stdout);
    for (size_t f = 0; f < shape[0]; f++)
    {
        for (size_t c = 0; c < shape[1]; c++)
        {
            for (size_t w = 0; w < shape[2]; w++)
            {
                for (size_t h = 0; h < shape[3]; h++)
                {
                    size_t token_index = index + f * shape[1] * shape[2] * shape[3] +
                                            c * shape[2] * shape[3] + w * shape[3] + h;
                    data[f][c][w][h] = atof(json + tokens[token_index].start);
                }
            }
        }
    }
    printf("Successfully extracted data\n");
    return data;
}

int get_layer_index(const char *key)
{
    char num_string[4] = {0};
    for (size_t i = 0; i < strlen(key); i++)
    {
        if (key[i] >= '0' && key[i] <= '9')
        {
            num_string[i] = key[i];
        }
        else
        {
            num_string[i] = '\0';
            if (strlen(num_string) > 0)
            {
                return atoi(num_string);
            }
        }
    }
    return -1;
}

int jsmn_token_length(jsmntok_t *tokens, int index) {
    int count = 1;
    int i = index + 1;

    for (int j = 0; j < tokens[index].size; j++) {
        count += jsmn_token_length(tokens, i);
        i += jsmn_token_length(tokens, i);
    }

    return count;
}


char *copy_token_string(const char *json, jsmntok_t tok) {
    int len = tok.end - tok.start;
    printf("attempting to copy token string: %.*s\n", len, json + tok.start);
    fflush(stdout);
    char *str = malloc(len + 1);
    if (!str) {
        perror("J Error: Memory allocation failed for string copy");
        return NULL;
    }
    strncpy(str, json + tok.start, len);
    str[len] = '\0';
    return str;
}


void parse_json_export(const char* json_str){
    jsmn_parser parser;

    jsmn_init(&parser);

#ifndef MAX_TOKENS
    int MAX_TOKENS;
    int extra_tokens = 0;
    do {
        extra_tokens += 1000;
        MAX_TOKENS = jsmn_parse(&parser, json_str, strlen(json_str), NULL, extra_tokens);
    } while(MAX_TOKENS == -1);
#endif

    jsmntok_t *tokens = malloc(MAX_TOKENS * sizeof(jsmntok_t));
    if (!tokens)
    {
        printf("Error: Memory allocation failed for tokens array.\n");
        return;
    }
    printf("successfully allocated that massive array\n");

    int token_count = jsmn_parse(&parser, json_str, strlen(json_str), tokens, MAX_TOKENS);

    printf("Token count: %d\n", token_count);
    fflush(stdout);
    if (token_count < 0)
    {
        printf("Error: Failed to parse JSON. Error code: %d\n", token_count);
        return;
    }

    if (tokens[1].type != JSMN_STRING)
    {
        printf("Error: layer count not found.\n");
        free(tokens);
        tokens = NULL;
        return;
    }
    layer_count = atoi(json_str + tokens[2].start);

    printf("Layer count: %zu\n", layer_count);
    model_layers = calloc(layer_count, sizeof(Layer));
    if (!model_layers)
    {
        perror("J Error: Memory allocation failed for model_layers");
        free(tokens);
        tokens = NULL;
        return;
    }
    //------------------------------------------------------------------------------------------
    size_t layer_index = 0;
    for (size_t i = 0; i < layer_count; i++)
    {
        Layer layer = {0};
        layer.weights.data = NULL;
        layer.biases.data = NULL;
        layer.configs.name = NULL;
        layer.configs.padding = NULL;
        layer.configs.activation = NULL;
        layer.configs.strides = 0;
        layer.configs.pool_size = 0;
        model_layers[i] = layer;
    }
    for (size_t i = 1; i < token_count - 1; i++)
    {
        if (tokens[i].type != JSMN_STRING) continue;

        char key[32] = {0};
        strncpy(key, json_str + tokens[i].start, tokens[i].end - tokens[i].start);

        if (strstr(key, "weights") || strstr(key, "biases"))
        {
            // printf("type: %d\n", tokens[i].type);
            printf("Found: %s\n", key);
            printf("next token: %.50s\n", json_str + tokens[i + 1].start);
            int shape[4] = {1, 1, 1, 1};
            int num_dims = extract_shape(json_str, tokens, i + 3, shape);
            int num_elements = shape[0] * shape[1] * shape[2] * shape[3];
            printf("%s shape: [%d, %d, %d, %d]\n", key, shape[0], shape[1], shape[2], shape[3]);
            if (num_elements == 0 || num_elements == 1)
            {
                printf("Error: num_elements should not be 0 or 1");
                return;
            }
            //---------------------------------------------------------------------------------
            Tensor tensor;
            tensor.num_elements = num_elements;
            memcpy(tensor.shape, shape, sizeof(shape));
            tensor.type = -1;
            tensor.data = NULL;
            printf("num_dims: %d, num_elements: %d\n", num_dims, num_elements);
            tensor.data = extract_data(json_str, tokens, i + 6 + num_dims, num_elements, tensor.shape);
            if (!tensor.data)
            {
                printf("Error: Failed to allocate memory for %s\n", key);
                continue;
            }
            printf("Extracting data for %s from index %zu with num_elements %d and shape [%d, %d, %d, %d]\n",
                key, i + 6 + num_dims, num_elements, tensor.shape[0], tensor.shape[1], tensor.shape[2], tensor.shape[3]);
            //---------------------------------------------------------------------------------
            layer_index = get_layer_index(key);
            if (strstr(key, "weights"))
            {
                model_layers[layer_index].weights = tensor;
            }
            else if (strstr(key, "biases"))
            {
                model_layers[layer_index].biases = tensor;
            }
            else
            {
                printf("Error: Unknown field in layer %s\n", key);
                FreeTensorData(&tensor);
                continue;
            }
            i += num_dims + num_elements + 2;
        }
        else if (strstr(key, "config"))
        {
            printf("Found: %s\n", key);
            Config config = {0};
            int config_token_index = i;
            printf("i + 2: %zi, i + true_token_size(tokens, i + 1): %zi which is: %.*s\n", i, i + 1 + jsmn_token_length(tokens, i + 1), (int)(jsmn_token_length(tokens, i + 1)),
                json_str + tokens[i + 1].start);
            printf("JSMN_STRING: %d, JSMN_ARRAY: %d, JSMN_OBJECT: %d\n", JSMN_STRING, JSMN_ARRAY, JSMN_OBJECT);
            size_t j = 0;
            for(j = i + 2; j < i + jsmn_token_length(tokens, i + 1); j+=2){
                if (tokens[j].type != JSMN_STRING) {
                    // printf("Error: Expected string token for config field, found type %d\n", tokens[j].type);
                    continue;
                }
                char field[32] = {0};
                strncpy(field, json_str + tokens[j].start, tokens[j].end - tokens[j].start);

                printf("field: %s, value: %.*s\n", field, tokens[j + 1].end - tokens[j + 1].start, json_str + tokens[j + 1].start);
                fflush(stdout);
                // auto *field_ptr = (strcmp(field, "layer_name") == 0) ? &config.name :
                //                   (strcmp(field, "padding") == 0)    ? &config.padding :
                //                   (strcmp(field, "strides") == 0)    ? &config.strides :
                //                   (strcmp(field, "activation") == 0) ? &config.activation :
                //                   (strcmp(field, "pool_size") == 0)  ? &config.pool_size : NULL;

                if (strcmp(field, "layer_name") == 0) config.name = copy_token_string(json_str, tokens[j + 1]);
                else if (strcmp(field, "padding") == 0) config.padding = copy_token_string(json_str, tokens[j + 1]);
                else if (strcmp(field, "strides") == 0) {
                    config.strides = atoi(json_str + tokens[j + (tokens[j + 1].type == JSMN_ARRAY ? 2 : 1)].start);
                    // config.strides = atoi(json_str + tokens[j + 2].start);
                    printf("strides at j + 1: %.*s\n", tokens[j + 1].end - tokens[j + 1].start, json_str + tokens[j + 1].start);
                    printf("strides at j + 2: %.*s\n", tokens[j + 2].end - tokens[j + 2].start, json_str + tokens[j + 2].start);
                    printf("strides types: %d, %d, %d\n", tokens[j].type, tokens[j + 1].type, tokens[j + 2].type);
                    printf("strides: %d\n", config.strides);
                }
                else if (strcmp(field, "activation") == 0) config.activation = copy_token_string(json_str, tokens[j + 1]);
                else if (strcmp(field, "pool_size") == 0) {
                    config.pool_size = atoi(json_str + tokens[j + (tokens[j + 1].type == JSMN_ARRAY ? 2 : 1)].start);
                }
                else
                {
                    printf("Error: Unknown config field %s at tokens[%zu]\n", field, j);
                    continue;
                }
            }
            printf("j ended on %zu\n", j);
            layer_index = get_layer_index(key);
            model_layers[layer_index].configs = config;
            int true_size = jsmn_token_length(tokens, i + 1);
            printf("true token size: %d\n", true_size);
            i += true_size;


            printf("Config: name=%s, padding=%s, strides=%d, activation=%s, pool_size=%d\n",
                config.name, config.padding, config.strides,
                config.activation, config.pool_size);
            printf("Layer %zu: %s\n", layer_index, config.name);
            printf("Weights shape: [%d, %d, %d, %d]\n", model_layers[layer_index].weights.shape[0], model_layers[layer_index].weights.shape[1],
                model_layers[layer_index].weights.shape[2], model_layers[layer_index].weights.shape[3]);
            printf("Biases shape: [%d, %d, %d, %d]\n", model_layers[layer_index].biases.shape[0], model_layers[layer_index].biases.shape[1],
               model_layers[layer_index].biases.shape[2], model_layers[layer_index].biases.shape[3]);
        }
        else continue;
        // size_t my_new_token_index = i + 1;
        Layer layer = model_layers[layer_index];
        // printf("looking at tokens[%zu]: %.50s\n", my_new_token_index, json_str + tokens[my_new_token_index].start);

        // printf("from tokens[%zu]: %s", i, json_str + tokens[i].start);
        // i += tokens[i].end - tokens[i].start;
        // printf(" to tokens[%zu]: %s\n", i, json_str + tokens[i].start);
    }
    for (size_t i = 0; i < layer_count; i++)
    {
        printf("Layer %zu:", i);
        printf("  Name: %s", model_layers[i].configs.name);
        printf("  Padding: %s", model_layers[i].configs.padding);
        printf("  Strides: %d", model_layers[i].configs.strides);
        printf("  Activation: %s", model_layers[i].configs.activation);
        printf("  Pool Size: %d\n", model_layers[i].configs.pool_size);
        PrintShape("weights", model_layers[i].weights);
        PrintShape("biases", model_layers[i].biases);
        fflush(stdout);
    }
    free(tokens);
    tokens = NULL;
}

Tensor ReadCIFAR10Binary(const char *filename, const size_t index) // restructured to only read 1 image at a time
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
// the CompareResults.py does this better. this function remains as a way of confirming output if changes are made.
void CompareResults()
{
    char *tf_data = read_file("tf_predictions.json");
    if (!tf_data)
        return;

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
            i++;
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
                    // printf("num_preds: %i\n", num_preds);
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
        // printf("i: %zi ", i);
        // printf("predicted: %i\n", c_outputs[i].predicted);
        fflush(stdout);
        float a = c_outputs[i].predictions[c_outputs[i].predicted];
        float b = tf_outputs[i].predictions[tf_outputs[i].predicted];
        // printf("a: %f, b: %f\n", a, b);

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

void ExportData()
{
    if (!c_outputs_initialised)
    {
        perror("X Error: c_outputs uninitialised");
        fflush(stderr);
        return;
    }

    FILE *fp = fopen("c_model_predictions.json", "w");
    if (!fp)
    {
        perror("failed to open file");
        fflush(stderr);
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
    printf("MAINING\n");
    fflush(stdout);
    char *json_data = read_file("model_weights.json");
    // printf("json_data length: %ld\n", strlen(json_data));
    if (!json_data)
    {
        perror("read operation on json file failed");
        return 1;
    }
    printf("read model_weights.json. now starting parse_json\n");
    log_file = fopen("debug_log.log", "w");
    parse_json_export(json_data);
    free(json_data);
    json_data = NULL;
    printf("parsed json, opening files\n");

    output_file = fopen("output_predictions.log", "w");

    Tensor image;
    c_outputs_initialised = 0;
    if (0)
    {//using an index that is not 0 may break the c outputs, but the inference will run just fine
        size_t image_index = 0;
        image = ReadCIFAR10Binary("test_batch.bin", image_index);
        RunInference(image, image_index);
        // FreeTensorData(&image);
        // image.data = NULL;
    }
    else
    {
        printf("completing %i batch items\n", BATCH_SIZE);
        for (size_t i = 0; i < BATCH_SIZE; i++)
        {
            image = ReadCIFAR10Binary("test_batch.bin", i);
            RunInference(image, i);
            // FreeTensorData(&image);
            // image.data = NULL;
        }
    }
    CompareResults();
    ExportData();

    fclose(log_file);
    fclose(output_file);

    return 0;
}
