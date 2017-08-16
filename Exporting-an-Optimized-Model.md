You'll typically want to use an "optimized" model in production. These models can be used on mobile phones, or on your own computers / servers. By optimized, I am referring to a model that is stripped to the bare components needed for inference. The [export.py](https://github.com/visipedia/tf_classification/blob/master/export.py) script will do the following:
 * converts all variables to constants
 * strip unused nodes in the graph
 * remove all training specific nodes in the graph
 * remove batch normalization operations by folding them into the convolutions. 

These models are easy to load on a mobile device or on a server. You can simple load in the graph protocol buffer and perform the inference. If you want to use [TensorFlow Serving](https://www.tensorflow.org/deploy/tfserve) on your production servers, check out the wiki on exporting for TensorFlow Serving [here](https://github.com/visipedia/tf_classification/wiki/Exporting-for-TensorFlow-Serving). 

To export your trained model, you can do the following:
```
$ python export.py \
--checkpoint_path $EXPERIMENT_DIR/logdir \
--export_dir $EXPERIMENT_DIR/inference_models \
--export_version 1 \
--config config/config_export.yaml
```

This will create a protocol buffer file called `optimized_model-1.pb` that contains your optimized model. To use the graph, you'll need to provide data to the `images` [placeholder node](https://www.tensorflow.org/api_docs/python/tf/placeholder). This node expects the data to have been preprocessed already (scaled, centered, etc.) and will pass the data immediately to the network. The output of the network can be accessed through the node named `Predictions`. These predictions can be treated as a probability distribution over your classes. 

Here is an example python script that loads the graph and passes an image through:
```python
import time

import numpy as np
from scipy.misc import imread, imresize
import tensorflow as tf


# Read the graph definition file
MODEL_PATH = '/Users/GVH/Desktop/cub_train/finetune/serving/optimized_model-1.pb'
with open(MODEL_PATH, 'rb') as f:
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(f.read())

# Load the graph stored in `graph_def` into `graph`
graph = tf.Graph() 
with graph.as_default():
    tf.import_graph_def(graph_def, name='')

# Create the session that we'll use to execute the model
sess_config = tf.ConfigProto(
    log_device_placement=False,
    allow_soft_placement = True,
    gpu_options = tf.GPUOptions(
        per_process_gpu_memory_fraction=1
    )
)
sess = tf.Session(graph=graph, config=sess_config)

# Get the input and output operations
input_op = graph.get_operation_by_name('images')
input_tensor = input_op.outputs[0]
output_op = graph.get_operation_by_name('Predictions')
output_tensor = output_op.outputs[0]

# Load in an image to classify and preprocess it
image = imread('/Users/GVH/Desktop/cropped_panda.jpg')
image = imresize(image, [299, 299])
image = image.astype(np.float32)
image = ((image / 255.)  - 0.5) * 2.
image = image.ravel()
images = np.expand_dims(image, 0)
    
# Get the predictions (output of the softmax) for this image
t = time.time()
preds = sess.run(output_tensor, {input_tensor : images})
dt = time.time() - t
    
print("Execution time: %0.2f" % (dt * 1000.))
    
# The probabilities should sum to 1
assert np.isclose(np.sum(preds[0]), 1)
    
sess.close()
```