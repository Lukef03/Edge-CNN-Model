#ifndef CNN_INFERENCE_H
#define CNN_INFERENCE_H

#include "tensor.h"

void PrintLayerData(Tensor t);

void PrintResults();

void RunInference(Tensor input_signal, int batch_index);

void FreeTensorData(Tensor *t);

#endif