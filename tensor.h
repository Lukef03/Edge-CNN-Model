#pragma once

typedef struct Tensor{
    float ****data;
    int shape[4];
    int num_elements;
    int type;
} Tensor;

typedef struct Prediction{
    int index;
    int label;
    int predicted;
    float predictions[10];
} Prediction;

typedef struct Config{
    char *name;
    char *padding;
    int strides;
    char *activation;
    int pool_size;
} Config;

typedef struct Layer{
    Tensor weights;
    Tensor biases;
    Config configs;
} Layer;