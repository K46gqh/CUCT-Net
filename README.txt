CUCT CODE README
==================

This folder contains a TensorFlow/Keras training pipeline for CUCT model. The code is organized around five Python files:

  cuct.py
  utils.py
  gen_ori.py
  MnL.py
  train_ori.py

At a high level:

  1. gen_ori.py loads NumPy training samples from disk.
  2. cuct.py builds the neural network model.
  3. utils.py provides custom neural-network blocks used by cuct.py.
  4. MnL.py defines loss and metric functions.
  5. train_ori.py wires everything together and runs training.


REQUIREMENTS
============

The scripts expect a Python environment with at least:

  numpy
  tensorflow
  keras
  matplotlib

The code uses Keras/TensorFlow APIs such as:

  keras.layers
  keras.models.Model
  keras.utils.Sequence
  tensorflow.distribute.MirroredStrategy
  tensorflow.keras.metrics.OneHotMeanIoU

Because the scripts mix imports from both "keras" and "tensorflow.keras",
the environment should use compatible TensorFlow and Keras versions.


DATA EXPECTATIONS
=================

The data generator in gen_ori.py expects NumPy files under this hard-coded
directory (can be edited to any folder):

  /scratch/qxg7/ground/data/aug_ori

For each sample ID, it expects two files:

  <ID>x.npy
  <ID>y.npy

For example:

  /scratch/qxg7/ground/data/aug_ori0x.npy
  /scratch/qxg7/ground/data/aug_ori0y.npy
  /scratch/qxg7/ground/data/aug_ori1x.npy
  /scratch/qxg7/ground/data/aug_ori1y.npy

Note that the path is concatenated directly with the ID and filename suffix.
There is no slash inserted between "aug_ori" and the ID. If the intended
layout is a directory named "aug_ori/" containing files like "0x.npy", then
the direct variable in gen_ori.py should include a trailing slash:

  direct = '/scratch/qxg7/ground/data/aug_ori/'

The current code assumes each x file can be indexed as:

  x[:, j]

for j from 0 to 31. Each resulting slice is expanded with a final channel
dimension and placed into one of 32 model inputs.

The label file y is converted into one-hot categorical form with 8 classes:

  y = to_categorical(y, num_classes=8)

The training script expects the final label shape to match:

  (153, 153, 8)


FILE: gen_ori.py
================

Purpose:

  Defines DataGenerator, a Keras Sequence used to load batches of training
  and validation data from .npy files.

Main class:

  DataGenerator

Constructor arguments:

  data_count
      Controls which sample IDs are used.

      If val is False:
        list_IDs = np.arange(data_count)

      If val is True:
        list_IDs = np.arange(data_count, 20000)

      With the default train_ori.py settings, training uses IDs 0 through
      17999, and validation uses IDs 18000 through 19999.

  val
      Boolean flag selecting training or validation IDs.

  batch_size
      Number of samples per batch.

  x_dim
      Stored but not currently used when allocating x_set. The generator
      currently hard-codes each model input batch as:

        (batch_size, 1001, 32, 1)

  y_dim
      Used when allocating y_set. In train_ori.py this is:

        (153, 153, 8)

  shuffle
      If True, sample order is shuffled at the end of each epoch.

Important methods:

  __len__()
      Returns the number of full batches per epoch. It uses floor division,
      so incomplete final batches are dropped.

  __getitem__(index)
      Selects sample IDs for one batch and calls __data_generation().

  on_epoch_end()
      Resets and optionally shuffles the sample indexes.

  __data_generation(list_IDs_temp)
      Allocates:

        x_set: list of 32 arrays, each shaped (batch_size, 1001, 32, 1)
        y_set: one array shaped (batch_size, 153, 153, 8)

      For every sample ID:

        1. Loads <ID>x.npy.
        2. Splits it into 32 separate inputs.
        3. Loads <ID>y.npy.
        4. Converts y to one-hot labels with 8 classes.
        5. Returns x_set and y_set.

Output format:

  The generator returns:

    x, y

  where x is a list of 32 input arrays and y is the one-hot segmentation
  target array.


FILE: utils.py
==============

Purpose:

  Provides custom layers, initializers, and convolutional blocks used by the
  model architecture in cuct.py.

Main components:

  EfficientNetConvInitializer
      Custom convolution kernel initializer. It computes fan-out from the
      kernel shape and returns random normal weights with standard deviation:

        sqrt(2.0 / fan_out)

      This is used inside SEBlock.

  Swish
      Keras Layer wrapper around tf.nn.swish.

  LayerScale
      Trainable per-channel scaling layer. It creates a gamma vector with
      shape:

        (projection_dim,)

      and multiplies the input tensor by gamma.

  ConvNextBlock(dim, x)
      ConvNeXt-style residual block:

        1. Depthwise 7x7 convolution.
        2. Layer normalization.
        3. 1x1 convolution expanding to 4 * dim channels.
        4. SELU activation.
        5. 1x1 convolution back to dim channels.
        6. LayerScale.
        7. Residual Add with the input tensor.

      The input tensor must have the same number of channels as dim because
      the final Add combines x and the block output.

  SEBlock(inputs, input_filters, se_ratio, expand_ratio)
      Squeeze-and-excitation style channel attention block:

        1. Averages the input over height and width.
        2. Applies a 1x1 convolution to reduce channels.
        3. Applies Swish activation.
        4. Applies a 1x1 convolution to restore channels.
        5. Applies sigmoid activation.
        6. Multiplies the resulting channel weights with the original input.

      Important note:

        The code computes reduced filters as:

          int(input_filters * se_ratio)

        In many SE implementations, this is often input_filters / se_ratio.
        Here, passing se_ratio=8 increases the intermediate channel count
        instead of reducing it.

  D_component(inputs, filters, kernel)
      Dilated convolution component:

        1. Conv2D with the provided kernel and dilation_rate=(1, 2).
        2. Layer normalization.
        3. 1x1 convolution to filters * 2 with SELU activation.
        4. 1x1 convolution back to filters.

  attention_block(inputs, attention_size)
      Defines a simple dense attention mechanism, but this function is not
      currently used by cuct.py.

      Note:

        Dense(1, activation='softmax') over a single unit will always produce
        1 for that unit, so this block may not behave as useful attention in
        its current form.

  D_block(num, size, d, inputs)
      Multi-branch convolution block used in input_net().

      It creates several branches with different convolution kernels:

        (3, 11)
        (3, 7)
        (3, 3)

      Each branch is passed through D_component(), then shifted/downsampled
      with Conv2D using the provided size and stride d. Skip branches are also
      included. The branches are concatenated twice, then compressed back down
      to num channels.

      Returns three tensors:

        conv
        conv1
        conv2

      cuct.py uses all three return values.


FILE: cuct.py
=============

Purpose:

  Defines the segmentation model architecture.

Imports from utils.py:

  D_block
  ConvNextBlock
  SEBlock

Main functions:

  input_net()
      Builds the shared feature extractor for one input tensor.

      Input shape:

        (1001, 32, 1)

      It applies:

        1. Three D_block stages.
        2. Extra convolution branches from D_block return values.
        3. Concatenation across channel axis.
        4. ConvNeXt-style residual blocks.
        5. Squeeze-and-excitation blocks.
        6. Width-reducing valid convolutions.
        7. Transposed convolutions for upsampling.

      Output:

        A feature map produced by conv7.

      The final 8-class softmax layer is commented out in this function.
      input_net() is used as a feature extractor, not the final classifier.

  u_net(inputs)
      Builds the final segmentation head over the merged feature maps from
      all 32 input streams.

      It follows a U-Net-like encoder/decoder pattern:

        1. Initial ConvNeXt blocks at 64 channels.
        2. Downsampling with stride (3, 3).
        3. Deeper ConvNeXt blocks at 192 and 576 channels.
        4. Transposed convolution upsampling.
        5. Skip concatenations.
        6. Final 1x1 Conv2D with 8 output channels and softmax activation.

      Output:

        Segmentation probabilities with 8 classes.

  combined_model()
      Builds the full model.

      It creates 32 Keras Input tensors:

        Input(shape=(1001, 32, 1))

      Then it creates one shared input_net() model and applies the same shared
      model to each of the 32 inputs. This means all 32 streams use the same
      weights for feature extraction.

      The 32 feature outputs are concatenated and passed to u_net().

      It returns a Keras Model whose input is the list of 32 input tensors and
      whose output is the final 8-class segmentation map.

      The function also calls:

        model.summary()

      so a full architecture summary is printed whenever the model is built.


FILE: MnL.py
============

Purpose:

  Defines loss and metric functions for segmentation training.

Functions:

  mse(y_true, y_pred)
      Returns the sum of squared error:

        sum((y_pred - y_true)^2)

  focal(y_true, y_pred)
      Computes a focal-loss style objective.

      Parameters inside the function:

        alpha = 0.25
        gamma = 2

      It clips predictions for numerical stability, computes categorical
      cross entropy manually, weights it with the focal factor, and returns
      the mean over pixels/samples.

  dice_coef(y_true, y_pred, smooth=1e-6)
      Computes a Dice coefficient over flattened y_true and y_pred.

      Note:

        The numerator uses 2 * intersection, but the returned expression is:

          2. * intersect / (denom + smooth)

        The smoothing value is only added to the denominator, not to the
        numerator.

  iou_loss(y_true, y_pred, smooth=1e-6)
      Computes 1 - IoU for each sample using axes [1, 2, 3].

  dice_loss(y_true, y_pred)
      Returns:

        1 - dice_coef(y_true, y_pred)

  dc_l(y_true, y_pred)
      Combined loss used by train_ori.py.

      It returns:

        dice_loss(y_true, y_pred) + focal(y_true, y_pred)


FILE: train_ori.py
==================

Purpose:

  Main training script. It builds the model, creates data generators, compiles
  the model, trains it, saves the best weights, saves the training history,
  and writes a learning-curve plot.

Main function:

  train_and_predict(l_r, epochs, folder)

Training flow:

  1. Prints status messages.
  2. Creates a TensorFlow MirroredStrategy for multi-GPU training:

       tf.distribute.MirroredStrategy()

  3. Inside the strategy scope:

       a. Builds the model with:

            cuct.combined_model()

       b. Defines training and validation generator parameters.

       c. Creates:

            train = gen_ori.DataGenerator(**params)
            val = gen_ori.DataGenerator(**val_params)

       d. Creates a mean-IoU metric:

            tf.keras.metrics.OneHotMeanIoU(num_classes=8)

       e. Creates an Adam optimizer using the provided learning rate.

       f. Compiles the model with:

            loss = MnL.dc_l

          and metrics:

            categorical_accuracy
            OneHotMeanIoU
            MnL.dice_coef
            MnL.focal

       g. Creates a ModelCheckpoint callback that saves the best model
          weights according to validation loss.

  4. Runs model.fit().
  5. Saves history.history as a .npy file.
  6. Plots train and validation categorical accuracy.
  7. Saves the plot as learning_curve.png.

Default settings when run directly:

  lr = 1e-4
  epoch = 100
  path = 'ori_weights'

So running:

  python train_ori.py

will call:

  train_and_predict(1e-4, 100, 'ori_weights')

Training data split:

  Training:

    data_count = 18000
    val = False
    IDs = 0 through 17999

  Validation:

    data_count = 18000
    val = True
    IDs = 18000 through 19999

Batch size:

  10

Expected output directory:

  /scratch/qxg7/ground_re/ori_weights

Files written by training:

  /scratch/qxg7/ground_re/ori_weights/weights.h5
  /scratch/qxg7/ground_re/ori_weights/history.npy
  /scratch/qxg7/ground_re/ori_weights/learning_curve.png

Important note:

  The output folder must already exist, or the script may fail when trying to
  save weights, history, or the plot.


HOW THE FILES WORK TOGETHER
===========================

The dependency chain is:

  train_ori.py
    imports gen_ori.py
    imports cuct.py
      imports utils.py
    imports MnL.py

The runtime flow is:

  1. train_ori.py starts.
  2. train_ori.py creates DataGenerator objects from gen_ori.py.
  3. train_ori.py calls cuct.combined_model().
  4. cuct.combined_model() creates 32 model inputs.
  5. Each input is processed by the same shared input_net().
  6. input_net() uses custom blocks from utils.py.
  7. The 32 feature outputs are concatenated.
  8. The merged feature tensor is passed to u_net().
  9. u_net() produces an 8-class softmax segmentation output.
 10. train_ori.py compiles the model using losses/metrics from MnL.py.
 11. model.fit() trains on batches from gen_ori.py.
 12. Checkpoints, history, and learning curves are saved.


RUNNING TRAINING
================

From this folder:

  python train_ori.py

Before running, check that:

  1. The Python environment has TensorFlow/Keras installed.
  2. The data files exist at the path expected by gen_ori.py.
  3. The output folder exists:

       /scratch/qxg7/ground_re/ori_weights

  4. The machine has enough memory/GPU capacity for:

       32 inputs
       batch size 10
       multi-GPU MirroredStrategy

If running on a machine without multiple GPUs, MirroredStrategy can still work
in some TensorFlow setups, but memory and device behavior should be checked.

QUICK FILE SUMMARY
==================

  cuct.py
      Model architecture. Builds a 32-input shared-feature segmentation model.

  utils.py
      Custom layers and blocks used by the model architecture.

  gen_ori.py
      Keras data generator for loading .npy samples and labels.

  MnL.py
      Losses and metrics: focal loss, Dice coefficient, IoU loss, combined
      Dice + focal loss.

  train_ori.py
      Training entry point. Compiles the model, trains it, checkpoints weights,
      saves history, and plots learning curves.

