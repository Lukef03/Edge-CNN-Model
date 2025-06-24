#ifndef CNN_INFERENCE_H
#define CNN_INFERENCE_H


#include "cnn_util_functions.h"
#include "tensor.h"

void PrintResults(Tensor results);
void AssignResults(Tensor t, int index);

void RunInference(Tensor input_signal, int batch_index);

#endif