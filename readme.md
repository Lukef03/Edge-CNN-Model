# CNN Model

## Contents

- [CNN Model](#cnn-model)
  - [Requirements](#requirements)
    - [Additional Files and Dependencies](#additional-files-and-dependencies)
  - [Usage Instructions](#usage-instructions)
- [CNN Overview](#cnn-overview)
  - [CNN Layer Types](#cnn-layer-types)
  - [Activation Functions](#activation-functions)
  - [Hyper-Parameters](#hyper-parameters)
- [Code Implementation](#code-implementation)
  - [json_parse](#json_parse)
    - [parse_json()](#parse_json)
    - [ReadCIFAR10Binary()](#readcifar10binary)
  - [tensor](#tensor)
  - [cnn_inference](#cnn_inference)
  - [cnn_weights](#cnn_weights)
  - [cnn_util_functions](#cnn_util_functions)
    - [FreeTensorData()](#freetensordata)
    - [PrintShape()](#printshape)
    - [RepairOutput()](#repairoutput)
    - [ApplyPadding()](#applypadding)
    - [CalculateSamePadding()](#calculatesamepadding)
  - [cnn_layers](#cnn_layers)
    - [General Function Parameters](#using-the-function-parameters)
    - [ConvolutionalLayer2d()](#convolutionallayer2d)
    - [MaxPooling2d()](#maxpooling2d)
    - [FlattenLayer()](#flatten2d)
    - [DenseLayer()](#denselayer)
    - [OutputLayer()](#output-layer)
- [Converting The Tensorflow Model to the C Model](#converting-the-tensorflow-model-to-the-c-model)
  - [Changing TensorfloowModel.py](#changing-tensorflowmodelpy)
  - [Changing The C Code](#changing-the-c-code)
    - [Changing cnn_inference.c](#changing-cnn_inferencec)
    - [Changing cnn_weights.h](#changing-cnn_weightsh)
- [Comparing Results](#comparing-results)
- [Workflow](#workflow)
  - [Top Level Workflow Diagram](#top-level-workflow)
  - [Inference Workflow Diagram](#inference-workflow)
  - [Convolutional Workflow Diagram](#convolutional-workflow)
  - [Max Pooling Workflow Diagram](#max-pooling--workflow)
  - [Flatten Layer Workflow Diagram](#flatten-workflow)
  - [Dense Layer Workflow Diagram](#dense-workflow)
- [Recomendations](#recomendations)
- [Converting the Model to a Regression Prediction Model](#converting-to-a-regression-prediction-model)

## Requirements

* The python script will require the tensorflow, keras, and numpy modules
* Tensorflow requires python 3.11
* Variable length arrays in the c model require C99
* An appropriate c compiler such as gcc

### Additional Files and Dependencies

* jsmn.h is a lightweight json parser API from https://github.com/zserge/jsmn
* The current implementation uses test_batch.bin for the input data from https://www.cs.toronto.edu/~kriz/cifar.html

## Usage Instructions

1. The python script needs to be run before the c code. it should generate 3 important files:
    * a .keras file if it is not already present
    * a json file containing an export of the trainable parameters
    * a json file containing the tensorflow output predictions
    The json files are requirements for the c code to function.
    The keras file is a saved instance of the tensorflow model which is used to prevent the need to recreate a new model, and by extension, all the exported parameters which will prevent any repeatable results.

2. to run the c code, run your compiler with all the c files.
    ```
    $ gcc -std=c99 -g -o json_parse *.c -lm
    $ gdb ./json_parse
    $ run
    ```
    You can type `q` to leave the gdb debugger if you need to recompile.

## CNN Overview

A Convolutional Neural Network is a machine learning algorithm that usually specialise in image classification, but are also used with regression analysis.
The current implementation uses the model for image classification, however the requirements to convert to a regression model should be limited.

You can refer to the code, or to this website as a very similar way to visualise the intended data transormation process
https://poloclub.github.io/cnn-explainer/

### CNN Layer Types

Put simply, the input data will flow through 4 types of network layers:
* The Convolutional layer extracts spacial features using a sliding window, known as a kernel, and applies the exported weights to the input data through said window.
* The Max Pooling layer will scale down the input, which allows following convolutional layers to extract features on a larger scale
* The flatten layer simply translates multidimensional data into a 1d array. this layer always preceeds the dense layers as they require 1 dimensional input
* Dense layers, also known as fully connected layers, generate outputs from the model. unlike previous layers which use sliding window techniques to filter data connections, all outputs of a dense layer are influenced by all of its inputs.

### Activation Functions

There are 2 activation functions in use in the current implementation, although in the code they are treated very similarly to the layers.

1. The Relu function is extremely basic, as it simply converts negative values to 0. it is used on all convolutional layer outputs, and on all dense layer outputs except for the final one.

2. The Softmax function will convert the output from the final dense layer into decimal probabilities. you could technically read the output from the final dense layer, as the largest output value will correspond with the predicted class, however this function normalises the data and makes it far more readable. this is the final function/layer and follows the last dense layer.

### Hyper-Parameters

There are several parameters in use by the tensorflow model code that will influence how the data is handled, and how the model performs; not to be confused with the exported trainable parameters in the json file, the Hyper-Parameters are effectively hardcoded into the c model. as far as i can tell, there is no concrete methodology for determining the correct combinations to use, you just need to experiment and see what returns the most accurate results.

* Kernel Sizes: defines the window sizes in either the convolutional layer, or pooling layercurrently a 3x3 tensor in the convolution layer, and a 2x2 window in the pooling layers
* Stride: essentially decribes how many steps the window takes when it slides positions. currently the stride is 1 in all convolution layers (meaning it doesnt skip any positions) and 2 in the pooling layers
* Padding: describes additional data that extends beyond the bounds of a given dimensions size. this can be used to conserve data at the borders of the input that may be skipped due to, as an example, a mismatch between the stride and the input size. current implementation uses "valid" which means no padding. There is also `same` padding which is however much padding is required to maintain the current size of the dataset based on the other hyperparameters.

The above parameters can be used to calculate the output size of a single dimension of a convolutional or max pooling layer with the formula `(input size - kernel size + 2 * padding) / stride + 1`

## Code Implementation

### json_parse

This file serves a few purposes, the primary one is to read and interpret data from externel files, originally just json files. it expects an input file, currently test_batch.bin, a weights export, model_weights.json and the tensorflow outputs for comparisons, tf_outputs.json
It also houses the main function.
There are a few hardcoded values that may need to be adjusted when the model changes
* MAX_TOKENS is the maximum number of expected tokens to receive from the weights export (including biases). a token is described in the jsmn documentation as the following

> The rudimentary jsmn object is a **token**. Let's consider a JSON string:
>
> 	'{ "name" : "Jack", "age" : 27 }'
>
> It holds the following tokens:
>
> * Object: `{ "name" : "Jack", "age" : 27}` (the whole object)
> * Strings: `"name"`, `"Jack"`, `"age"` (keys and some values)
> * Number: `27`
>
> In jsmn, tokens do not hold any data, but point to token boundaries in JSON
> string instead. In the example above jsmn will create tokens like: Object
> [0..31], String [3..7], String [12..16], String [20..23], Number [27..29].
>
> Every jsmn token has a type, which indicates the type of corresponding JSON
> token. jsmn supports the following token types:
>
> * Object - a container of key-value pairs, e.g.:
> 	`{ "foo":"bar", "x":0.3 }`
> * Array - a sequence of values, e.g.:
> 	`[ 1, 2, 3 ]`
> * String - a quoted sequence of chars, e.g.: `"foo"`
> * Primitive - a number, a boolean (`true`, `false`) or `null`
>
> Besides start/end positions, jsmn tokens for complex types (like arrays
> or objects) also contain a number of child items, so you can easily follow
> object hierarchy.
>
> This approach provides enough information for parsing any JSON data and makes
> it possible to use zero-copy techniques.

It is expected this number should be greatly reduced when converting to regression analysis due to losing a dimension. I dont know what the formula is to accurately predict the size of the parameters export, the value is determined after generating the file, but if the json file is formatted, then the tokens should be less than the number of lines on the file.

* BATCH_SIZE represents the quantity of inputs to be processed at once. the current implementations input contains 10000 images so batch size should never exceed 10000

#### parse_json()

This function is the primary function for reading the exported weights and bias data, and sorting them into the appropriate data structures. details on how to use the jsmn library can be found in the corresponding documentation at https://github.com/zserge/jsmn.

The extract_shape(), extract_data() and get_layer_index() functions are all functions compartmentalised from parse_json, and handle the extraction of specific peices of data for use by the primary function.

Weights biases and even inputs are stored in the data structure Tensor. a tensor is just a matrix with n dimensions, in our case 4. this does provide some redundant dimensions in the case of the inputs and biases, which is something that could be refactored in the future. The tensors contianing this data are stored in arrays found in the file cnn_weights.h.

The format of all tensors are in the direction they are read from, as it needs to match the input data array. note that for the same reasons, the format differs from the input tensors.

The format for layer weights is [width, height, input channels, output channels].
the format for bias tensors is [1, 1, 1, neuron quantity].

These both appear for convolutional and for dense layers. the input channels and output channels correspond with the neuron quantity of the input and output of that layer. the neuron quantity, or filter quantity, is the number of differing filters that are applied to the input data set. this number typically ascends the deeper into the network you progress. the reason both dimensions are represented is because there needs to be a new filter for each connection between neurons, not just for each neuron in a given layer.

#### ReadCIFAR10Binary()

This function specifically fits the formatting of the CIFAR 10 image libraries binary files more suitable for the c application. Details on how the binary data is formatted is detailed in the code, and on the source website https://www.cs.toronto.edu/~kriz/cifar.html

>  ..., the first byte is the label of the first image, which is a number in the range 0-9. The next 3072 bytes are the values of the pixels of the image. The first 1024 bytes are the red channel values, the next 1024 the green, and the final 1024 the blue. The values are stored in row-major order, so the first 32 bytes are the red channel values of the first row of the image.
>
> Each file contains 10000 such 3073-byte "rows" of images, although there is nothing delimiting the rows. Therefore each file should be exactly 30730000 bytes long.
### tensor

The tensor.h file contains 2 structs that are heavily utilised in the code.

1. Tensor is an n dimensional matrix used for storing input, weights, and bias data.
`float ****data;` is a multidimensional array containing the struct's data. The format of which differs between inputs and parameters and is defined by the shape field.
`int shape[4];` is an array containing the sizes of each dimension, as the arrays are defined using malloc or calloc, you cannot use the sizeof function to find their lengths. the formats for each tensor type is as follows:
    * The input tensors are read channels first, in the format `[0, channels, height, width]`. note that for the purpose of the input tensor the output channel (the first dimension) is moot, as there is no need to store any layer specific data. therefore this value should always be 1.
    * The bias tensors only use the final dimension, they are a linear list with all other dimensions being 1.
    * The weights tensors, use all dimensions, as these will contain the largest number of dimensions when exported. they us the format `[width, height, input channels, output channels]`.
    Note that the formats for inputs and weights are inverse. This is due to how each of their data arrays have been exported and read, as the data is flattened, the formatting becomes very strict unless you can figure out how to untangle it.

    `int num_elements;` should simply represent the product of the elements in `shape`. It is mostly used for validation purposes and for readability.
    `int type;` represents the label or the actual class that the input belongs to. Again, this is for testing and validation purposes and would not be present with new inputs. On weights and bias tensors, which don't have a type, this value should be `-1`, otherwise it is a value from 0-9.

2. Prediction is used for analysing and storing the outputs when a batch size larger than 1 is used.
`int index;` refers to the batch index, or which input this prediction belongs to.
`int label;` equivalent to `type` from the Tensor struct, defines the actual class the input belonged to, and will not be used when real, new data is being processed by the model.
`int predicted;` represents the index of the following field `predictions` that contains the largest value, and therefore, also represents the class that the model has assigned to this input.
`float predictions[10];` is an array containing the decimal probability of the input belonging to each class, 10 values for 10 clases.


### cnn_inference

This class shouldnt contain any of its own interesting functions. the file is responsible for moving the input signal through the layers of the CNN model. the layer order and quantities are defined here as well as controlling the input parameters. The functions `FreeTensorData()` and `AssignResults()` are util functions and need to be moved to another appropriate file.

### cnn_weights

Even moreso than the cnn_inference file, the cnn_weights.h file is where the majority of the models hardcoding is present. it contains the arrays that store all tensor data, as well as the global variables; which includes, the weights, biases, and outputs of each layer, the log and output file declarations, and several static values that reflect the design choices from the tensorflow python code. if changes are made there, this file will likely need to undergo significant refactoring.

### cnn_util_functions

#### FreeTensorData()
Recieves a pointer to a tensor and frees each dimension of its `data` member.

#### PrintShape()
Receives a given tensor and a string to use as a label for debug output readabilityy. prints out the values of all members of a tensor struct.

#### RepairOutput()
Receives a data input tensor and the values for a layers output shape. the function will free the output tensor and use calloc to reuse it with the new dimensions provided. the use of this function assumes the need to reuse output arrays when there are multiple occurances of the same layer type, to reduce large duplicate or idle data structures and to alleviate some level of hardcoding.

#### ApplyPadding()
Recieves your input data, the desired padding and the new `output_height` and `output_width` and returns a new padded tensor with these dimensions applied. if passed padding is 0, it will return the original input tensor as it was.

#### CalculateSamePadding()
intended to be used in the run_inference function. Receives the input shape, kernel shape, and stride and will return an int for whatever the padding value should be that would maintain the original size of the input after it passes through the layer.

### cnn_layers

This file contains the algorithm logic for all the layers and activation functions of the neural network, and we will break down how each layer is intended to operate.

#### Using The Function Parameters
Most of the functions have very similar parameter usage. each layer has an input and output tensor, with the initial input tensor coming from `input_signal`; the remianing output tensors `layer_output1` and `layer_output2` are used in an alternating pattern on every layer to keep input and output tensors separate, and the data clean from the `RepairOutput()` function.

Convolutional layers and Dense layers have requirements for weights and biases during their operation, which is passed as a parameter. The weights and biases, stored in `conv2d_kernels`, `conv2d_biases` and `dense_weights`, `dense_biases`, are all populated in the `json_parse.c` file and you only need to match their index with the corresponding occurance of that layer type. for example, the second convolutional layer receives `conv2d_kernels[1]` and `conv2d_biases[1]` as parameters.

The Max Pooling layers will receive the `POOL_SIZE` and `POOL_STEP` values as parameters instead

```c
ConvolutionalLayer2d(layer_output2, &layer_output1, conv2d_kernels[1], conv2d_biases[1]);
MaxPooling2d(layer_output1, &layer_output2, POOL_SIZE, POOL_STEP);
```

#### ConvolutionalLayer2d()
Despite the name, the layers labelled 2d are actually expecting a 4d tensor.
The Convolutional layer is a core part of the neural network that can extract spacial features by utilising a sliding window through the input data. the input data should be a 3d tensor, with its first dimension (of the 4) having a shape of 1. the last 2 dimensions represent the values that comprise an image, and the second dimension represents input channels, or the output neurons of the previous layer, each of which will have its own interpretation of the image input data.

The kernel is another tensor, in our case, and usually a 3x3 tensor, whose values are derived from the exported kernel weights. a single kernel will scan one entire image from a single input channel, but new kernel weights need to be used, not just for each output neuron, but each connection between the input and output neurons, which is what provides us the 4 dimensions.
For each step the kernel takes as it slides through the input data, it needs to perform the dot operation. the 3x3 kernel needs to line up with a 3x3 subset of the image, and each value in the input is multiplied with a kernel weight in the correlating position, and each product from that subset needs to be added together with the bias that correlates with that output neuron. the dot product with the added bias from each kernel position correlates with a single output pixel, resulting in an output tensor smalled that the input, which is expected. An important note to make is that the bias needs to be applied to the output pixels from all channels, which means that the loop structure should look like this:
```c
for (size_t f = 0; f < kernel.shape[3]; f++)
{
    for (size_t w = 0; w < output_width; w++)
    {
        for (size_t h = 0; h < output_height; h++)
        {
            for (size_t c = 0; c < kernel.shape[2]; c++)
            {
                for (size_t kh = 0; kh < kernel.shape[1]; kh++)
                {
                    for (size_t kw = 0; kw < kernel.shape[0]; kw++)
                    {
```

After the output pixel value has been calculated with the bias applied, the final step is to apply the relu activation function, which will simply convert any negative values to 0.

#### MaxPooling2d()
The max pooling layer operates in a similar manner to the convolutional layer, but performs a different function. The max pooling layer performs the sliding window method similar to the convolutional layer, however there is no data manipulation, it only returns the largest value scanned by the kernel. Therefore, there will be no weights or biases found for this layer. the purpose of this layer is to intentionally reduce the size of the input, to allow succeeding convolutional layers to work with spacial features on a larger scale. As such, you may notice that every pooling layer is followed by a convolutional layer, and the final convolutional layer has no following pooling layer.

#### Flatten2d()
As previously described, the flatten layer only exists to take the 3d input tensor and convert it to a 1d tensor. the pattern should leave the data in the same order as if reading left to right, ie, row by row. The output will have a changed shape but should keep the same number of elements, and should not change or remove any of the values. the flatten layer needs not to be repeated as it simply serves to allow the input to be processed by the following dense layers.

#### DenseLayer()
The Dense layer is used to produce the models output. while it does use its own set of weights and biases, and in the same way as a convolutional layer, it should be observed that each neuron will process the entire input, as this layer lacks any kernels, hence its alternative name "fully connected layer". as such, the exported dense layer weights only contain 2 dimensions, dropping those used in the kernel shape, leaving only the input and ouput channel weights.

#### Output Layer
the output layer, which in our case is only comprised of a single activation function converts the results from the final dense layer to readable information. for the current image classification purposes, this takes the form of the softmax activation function, which we use to convert a set of values so that they all add up to 1, or in other words, decimal probabilities.

For each output neuron, softmax calculates the exponential, which is eulers number raised to the power of that neurons input value, or unconverted class probability, and divides it by the sum of the exponential of every neurons value, including its own.

## Converting the Tensorflow Model to the C Model

### Changing TensorFlowModel.py
The python code uses the tensorflow and keras libraries to build and train the machine learning model. The official documentation can be found [here](https://www.tensorflow.org/api_docs/python/tf) but we will summarise the important parts.
The intitial empty model is represented with the `Sequential` class, and each of the layers need to be added using the `add()` member function which only requires an object instance of the class you are trying to add.

* [Convolutional Layers](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2D)
`filters` describes the output channels, this is usually an ascending value over muliple layer occurances.
`kernel_size` is a tuple for the shape of the kernel, in most cases this is 3x3. there is no default value
`strides` is the step size, the expected input is a tuple as each value is a different stide for each direction, it defaults to (1, 1) which is what we use but a non symmetrical stride is not implemented in the code. while this should only require an additional parameter and a couple small modifications to implement, this feature is not present for 1d data.
`padding` defaults to valid, which is none, but it can be useful to account for the border data being skipped by kernels on odd sizes input data. `same` padding can be used to maintain the size of the data set after the layer operation.
`activation` will need to be specified as `"relu"` as it defaults to none. you may also want to try sigmoid or tanh.
* [Pooling Layers](https://www.tensorflow.org/api_docs/python/tf/keras/layers/MaxPool2D)
`pool_size` equivelant to `kernel_size`, defaults to (2, 2)
`strides` you may want to specify as it defaults to `pool_size` which is unlikely to be 1
`padding` also defaults to `"valid"` however if the stride is not 1 you may want to add some padding to avoid border skips.
* [Flatten Layers](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Flatten)
has no parameters
* [Dense Layers](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense)
`units` is equivelant to `filters`, the last dense layer should have the number of classes for this value if doing classification, or 1 for regression prediction
`activation` needs to be specified `"relu"` as it defaults to none. activation function should be redundant on the final dense layer

After the model is built, it needs to be compiled and trained.
```python
model.compile(optimizer='adam',
               loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
               metrics=['accuracy'])

history = model.fit(train_images, train_labels, epochs=10,
                     validation_data=(test_images, test_labels))
```
The training process will take some time, so after the first time this is completed, the model should be saved using
```python
model.save("my_test_model.keras")
```
and loaded at the beginning of the code with
```python
model = models.load_model('my_test_model.keras')
```

The last two code blocks of the python file are important as they are responsible for exporting the data as json files to be read with in the c model.
The first exports the weights and biases and formats with objects for each layer + data type. each of these objects has an array for the shape and an array for the data.
`shape` is in the format [width, height, input channels, output channels], which we will again mention is inverse of the input tensor format. biases will only show 1 value which will be at index 0 in the 4d tensor shape array.
`data` is a flattened array whose elements are the same quantity as the product of its shape. because of the flattened array and the shape format, this needs to be obeyed in the current implementation, and it is not reformatted.
The second exports the tensorflow models outputs for comparison purposes with three values for each prediction:
`image_index` describes the objective index of the input from the batch range
`true_label` is the class index the input really belongs to, ie, the desired output
`predictions` is an array of the softmax outputs, or the decimal probabilities for each class. the highest value in this array is the prediction, and its index will hopefully match the value in `true_label`.

### Changing the C Code

#### Changing cnn_inference.c

Once you have your new model, there will need to be some changes to the c code to work with the new model design, mainly in cnn_inference.c. currently the layer order is mostly hardcoded, as the information that can be derived from the tensorflow weights export only reflects the layers with weights and biases associated, ie, only the convolutional and dense layers, but nothing on pooling, flatten and output layers. The functions and their parameters for each layer can simply be called one by one in the same order as your tensorflow model, and keep in mind of the manual indexing with the weights and bias Tensor arrays. You do not need to free any additional data structures, if you free the input signal you will get a SIGABRT error.

#### Changing cnn_weights.h

The next step is changing the weights containers. currently there are variable length arrays that contain the tensor objects created to store all the imported weights and biases from the tensorflow model. You will simply need to change the values of `NUM_CONV_LAYERS` and `NUM_DENSE_LAYERS` to the new appropriate values. In addition, some hyper-parameters are reflected and you will want to change these accordingly as well
`POOL_SIZE` is the window size of the pooling layers, and is applied to every such layer.
`CONV_STEP` and `POOL_STEP` is the stride for all convolutional layers and pooling layers.
`CONV_PADDING` and `POOL_PADDING` control a specified amount of padding to surround the dataset, apon entry to the layer. change to `0` for valid padding. pass the return value of the function `CalculateSamePadding()` instead to find the required padding value for `same` padding.

Finally, `CIFAR10_CLASSES` is used to define the output size, if your model still uses classification then this number will need to reflect the number of outputs, or classes you have. if you are using regression prediction, then this value should either be 1, or refactored out of the code.

## Workflow

### Top Level Workflow Diagram

![Top Level Workflow](/images/Top%20Level%20Workflow%20Diagram.png)

### Inference Workflow Diagram

![Inference Workflow](/images/Inference%20Workflow%20Diagram.png)

### Convolutional Workflow Diagram

![Convolutional Workflow](/images/Convolutional%20Workflow%20Diagram.png)

### Max Pooling Workflow Diagram

![Max Pooling Workflow](/images/MaxPooling%20Workflow%20Diagram.png)

### Flatten Workflow Diagram

![Flatten Workflow](/images/Flatten%20Workflow%20Diagram.png)

### Dense Workflow Diagram

![Dense Workflow](/images/Dense%20Workflow%20Diagram.png)

## Comparing Results

A model comparison can be done by running the included python script `CompareResults.py`
Currently, the c model only imports tensorflows "trainable parameters" and doesnt touch any of the optimisation parameters. apparently this can make around a 6% difference in results, however as we will see, the range is a fair bit broader than that.

The models returned with a 5.7% disagreement rate, and an average prediction variance of 3.6%.
A test done with `same padding` on all the convolution layers made a significant improvement to the results. with a disagreement rate of 2.3%, and an average variance of 1.5% despite the small improvements to the actual accuracy of the model when comparing the graphs from `per_class_accuracy.png` before and after the addition of padding. additionally, the cases where the models disagreed were tipped heavily in favour of the c model, showing significantly more balanced rates of correct predictions, with a slight edge to the c model; which was correct in 32% of disagreements from 28%, compared to the tensorflow models 31% down from 41%.

If we take a look at the graph found in `certainty_scatter.png` we can observe the end of the graph indicating that the more certain the models are, the more similar in outputs they are.
![Certainty vs Certainty Difference](/results/certainty_vs_difference.png)
Less obviously the graphs found in both `certainty_scatter.png` and `certainty_vs_difference_by_model.png` both show a similar data that supports this trend.
![Certainty Scatter Plot](/results/certainty_scatter.png)
![Certainty vs difference by model](/results/certainty_vs_difference_by_model.png)

The histogram found in `certainty_difference_histogram.png` shows the significant proportions of outcomes where the models predictions vary by less than 1%, which according to the python script, 38% of results have a <%1 difference
![Histogram of Certainty Differences](/results/certainty_difference_histogram.png)

Among the where the models return different predictions, the c model, when correct, averages at a 41% certainty, whereas the tensorflow model averages at 42% certainty. Despite the similar averages, the tensorflow model has been correct when the models disagree 41% of disagreements, compared to the c models 28%.

## Recomendations

1. For better readability, the Tensor struct could be split into 3 separate appropriate structs for biases, weights and inputs, to eliminate moot dimensions. Alternatively, if a way to have a variable dimensional array can be implemented, this would likely be more useful, however, the limitations of c compared to c++ prevent the use of vectors, and functions and contructors inside a struct or class that would likely be very useful in implementing this feature.

2. There are currently many utility functions spread across the cnn_inference, cnn_layers, and json_parse files. These should quite easily be able to be combined into a new file cnn_util_functions to reduce code duplication.

3. use cmake to automate some of the development process and catch some of the error vomits from the compiler.

4. automate conversion of layer structure and hyper parameters, likely using function pointers. however this will require additional export data

## Converting to a Regression Prediction Model

The process of converting the model for regression prediction, as opposed to classification appears to be fairly minimal, and in fact, most of the work will likely be in finding an accurate model structure rather than the repurposing. There will be a few steps in this process:
* change the output neurons from 10 to 1, although additional neurons can be used in some cases.
* change the output layers activation function to relu from softmax, as softmax is used for probability distribution.

Thats literally it, no more than a few lines of code. however, when this happens, there would likely need to be some major changes to the actual layer structure, which isnt necessarily specific to a regression prediction model, but will need to be done to accomadate the expected assay data. so we will discuss what that will involve, and what needs to be experimented with as the model structure will be expected to deviate from what it is now.
* the tensor shape should be changed from 4d to 3d for inputs and kernels
* the input processing needs to be able to identify and extract the correct current data from the input, which i assume is those transient csv files
* the flatten layer will still be required as the data is technically still 3d not 1d.
* convolution and pooling layers will need to be adjusted for the new data sizes.
* there are other types of pooling layers, that dont necessarily return the largest value, that could be implemented during experimentation. although it is recommended to stick with functionality available in tensorflow, or whichever machine learning library ends up being used for training.
* kernel/window sizes and stride may need to be considered to work around the step size of the input data so that values arent skipped to early. again this will require experimentation and may even turn out to be a non-issue.

All these changes will need to be reflected in both the c code and the python code as a mismatch will serious innacuracy at best, and major crashes at worst.