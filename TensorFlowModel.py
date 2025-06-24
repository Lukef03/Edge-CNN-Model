import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt
import numpy as np
import json
import os

(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0


class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck']

# plt.figure(figsize=(10,10))
# for i in range(25):
#     plt.subplot(5,5,i+1)
#     plt.xticks([])
#     plt.yticks([])
#     plt.grid(False)
#     plt.imshow(train_images[i])
#     # The CIFAR labels happen to be arrays,
#     # which is why you need the extra index
#     plt.xlabel(class_names[train_labels[i][0]])
# plt.show()

model_path = "my_test_model.keras"
if os.path.exists(model_path):
    model = models.load_model('my_test_model.keras')
else:
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3), padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10))
    print("compile")
    model.compile(optimizer='adam', loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
    print("fit")
    history = model.fit(train_images, train_labels, epochs=10, validation_data=(test_images, test_labels))
    model.save("my_test_model.keras")


model.summary()

# print("plot")
# plt.plot(history.history['accuracy'], label='accuracy')
# plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
# plt.xlabel('Epoch')
# plt.ylabel('Accuracy')
# plt.ylim([0.5, 1])
# plt.legend(loc='lower right')
# plt.show()
# print("evaluate")
# test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)

# print(test_acc)

def debug_convolution_dot_product(input_image, conv_weights, biases, out_channel_index=0, y=0, x=0):
    """
    Visualize dot product for a single convolution operation.
    :param input_image: shape (H, W, C) - one image
    :param conv_weights: shape (KH, KW, IC, OC)
    :param biases: shape (OC,)
    :param out_channel_index: which output filter/kernel to use
    :param y: top-left y coordinate of receptive field
    :param x: top-left x coordinate of receptive field
    """
    kernel = conv_weights[:, :, :, out_channel_index]  # shape (KH, KW, IC)
    bias = biases[out_channel_index]

    kh, kw, ic = kernel.shape
    patch = input_image[y:y+kh, x:x+kw, :]  # shape (KH, KW, IC)

    print(f"Patch shape: {patch.shape}, Kernel shape: {kernel.shape}")

    total = 0.0
    for ky in range(kh):
        for kx in range(kw):
            for c in range(ic):
                input_val = patch[ky, kx, c]
                weight_val = kernel[ky, kx, c]
                product = input_val * weight_val
                total += product
                print(f"Input[{ky},{kx},{c}] = {input_val:.6f} * "
                      f"Weight[{ky},{kx},{c}] = {weight_val:.6f} -> {product:.6f}")

    print(f"Sum = {total:.6f} + Bias = {bias:.6f}")
    output_val = max(0, total + bias)
    print(f"ReLU(Max(0, Sum + Bias)) = {output_val:.6f}")


np.set_printoptions(threshold=np.inf, linewidth=200, precision=4, suppress=True)

# Use only the first image (wrapped in a batch dimension)
first_image = np.expand_dims(test_images[0], axis=0)  # shape: (1, H, W, C)
nth_image = np.expand_dims(test_images[0], axis=0)  # shape: (1, H, W, C)

# Build intermediate model
layer_names = [layer.name for layer in model.layers]
intermediate_model = Model(inputs=model.inputs, outputs=[model.get_layer(name).output for name in layer_names])

# Predict on only one sample
intermediate_outputs = intermediate_model.predict(nth_image)

# Assuming this is for the first conv layer
conv_layer = model.get_layer('conv2d')  # change this name if different
weights, biases = conv_layer.get_weights()  # weights shape: (KH, KW, IC, OC)


image = np.squeeze(nth_image)  # remove batch dimension, shape (H, W, C)

# Print how the top-left pixel (0,0) of the output is computed for output channel 0
for i in range(3):
    debug_convolution_dot_product(image, weights, biases, out_channel_index=0, y=0, x=i)


# Print outputs for only that one sample
#print(nth_image)
for name, output in zip(layer_names, intermediate_outputs):

    print(f"Layer: {name}, Output shape: {output.shape}")
    layer = model.get_layer(name)
    if("conv" in name or "dense" in name):
        print(f"weights: {layer.get_weights()[0].flatten()[:20]}")
        print(f"biases: {layer.get_weights()[1].flatten()[:20]}")
        if("conv" in name):
            print(f"data: {np.squeeze(output)[:20]}")  # squeeze removes batch dimension for readability'
        else:
            print(f"data: {np.squeeze(output)}")
    else:
        print(f"data: {np.squeeze(output)}")
    print("\n" + "="*60 + "\n")

# Get predictions
probability_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])
predictions = probability_model.predict(test_images)



# Function to plot image and prediction
def plot_image(i, predictions_array, true_label, img):
    predictions_array, true_label, img = predictions_array[i], true_label[i][0], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])

    plt.imshow(img, cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)
    if predicted_label == true_label:
        color = 'blue'
    else:
        color = 'red'

    plt.xlabel("{} {:2.0f}% (True: {})".format(class_names[predicted_label],
                                100*np.max(predictions_array),
                                class_names[true_label]),
                                color=color)

# Function to plot prediction confidence
def plot_value_array(i, predictions_array, true_label):
    predictions_array, true_label = predictions_array[i], true_label[i][0]
    plt.grid(False)
    plt.xticks(range(10))
    plt.yticks([])
    thisplot = plt.bar(range(10), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)

    thisplot[predicted_label].set_color('red')
    thisplot[true_label].set_color('blue')


# def print_result(i, predictions_array, true_label):
#     predictions_array, true_label = predictions_array[i], true_label[i][0]



# Plot the first 15 test images with predictions
num_rows = 7
num_cols = 5
shown_images = num_rows * num_cols
num_images = len(test_images)
plt.figure(figsize=(2*num_cols*2, 2*num_rows))
for i in range(shown_images):
    plt.subplot(num_rows, 2*num_cols, 2*i+1)
    plot_image(i, predictions, test_labels, test_images)
    plt.subplot(num_rows, 2*num_cols, 2*i+2)
    plot_value_array(i, predictions, test_labels)

plt.tight_layout()
plt.show()



# def numpy_to_c_array(name, array):
#     flat = array.flatten()  # Convert multi-dimensional array to 1D for simplicity
#     c_array = f"float {name}[] = {{\n    " + ", ".join(f"{x:.6f}" for x in flat) + "\n};\n"
#     return c_array

# # Create a file to write the C arrays
# with open("model_parameters.h", "w") as f:
#     for idx, weight_array in enumerate(weights):
#         array_name = f"layer_{idx}_weights"
#         c_array_str = numpy_to_c_array(array_name, weight_array)
#         f.write(c_array_str)

# model_json = model.to_json()
# with open('model_export.json', 'w') as json_file:
#     json_file.write(model_json)

model_weights = {}
model_weights["layer_count"] = len(model.layers)
for i, layer in enumerate(model.layers):
    if len(layer.get_weights()) > 0:
        weights, biases = layer.get_weights()
        model_weights[f"{i}_{layer.name}_weights"] = {
            "shape": weights.shape,
            "data": weights.flatten().tolist()
        }
        model_weights[f"{i}_{layer.name}_biases"] = {
            "shape": biases.shape,
            "data": biases.tolist()
        }
    config = layer.get_config()
    hyperparams = {
        "layer_name": layer.name
    }
    for param in ['padding', 'strides', 'activation', 'pool_size']:
        if param in config:
            hyperparams[param] = config[param]
    model_weights[f"{i}_{layer.name}_config"] = hyperparams

with open('model_weights.json', 'w') as f:
    json.dump(model_weights, f, indent=4)


output_data = []
for i in range(10000):
    prediction = [format(float(x), '.15f') for x in predictions[i]]
    true_label = int(test_labels[i][0])
    output_data.append({
        "image_index": i,
        "true_label": true_label,
        "predictions": prediction
    })

with open("tf_predictions.json", "w") as f:
    json.dump(output_data, f, indent=2)