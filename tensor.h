#pragma once

typedef struct
{
    float ****data;
    int shape[4];
    int num_elements;
    int type;
} Tensor;

typedef struct
{
    int index;
    int label;
    int predicted;
    float predictions[10];
} Prediction;
