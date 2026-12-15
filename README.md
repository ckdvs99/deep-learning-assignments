# Deep learning assignments

Four programming assignments from CAP 6619 (Deep Learning) at Florida Atlantic University, fall 2023. This was coursework for FAU's MS in Artificial Intelligence.

The course project from the same class is in a separate repository, `drl-intrusion-detection`.

## Problem

Each notebook answers one assignment. Together they move from a single neuron trained by hand to a convolutional network:

| Notebook | Question |
|---|---|
| `02_gradient_descent_learning_rates.ipynb` | How does the learning rate change gradient-descent training of one sigmoid neuron? |
| `03_mnist_dense_network_depth_width.ipynb` | How do more layers and more nodes change training and validation loss on MNIST? |
| `04_spotify_binary_classifier_tuning.ipynb` | Which dense-network configuration best predicts a binary label from song features? |
| `06_cifar10_cnn_augmentation_batchnorm.ipynb` | What do data augmentation and batch normalisation do to a CIFAR-10 CNN? |

These are the four assignments that had code; no notebooks exist for assignments 1 and 5.

## Method

- **Assignment 2:** a NumPy neuron with two inputs, a bias and a sigmoid output, trained by batch gradient descent for 50 iterations on ten labelled points. It is trained at learning rates 1, 0.5, 0.1 and 0.01, and each run plots the decision boundary and the cost curve.
- **Assignment 3:** each MNIST digit is reduced to four features, the mean pixel value of each image quadrant. Five Keras networks with tanh hidden layers (one layer of 16, 64 or 128 nodes; two layers of 128+16 or 128+64) are trained with SGD at learning rate 0.0001 for 30 epochs, with 20% of the training set held out for validation.
- **Assignment 4:** a preprocessed Spotify song table with a binary target is split 72/18/10 into training, validation and test sets. Five ReLU networks that differ in depth, width and SGD learning rate are trained for 50 epochs. The one with the lowest validation loss is retrained on training plus validation data and scored once on the test set.
- **Assignment 6:** a CNN with two convolution blocks (32 and 64 filters), a 512-unit dense layer and dropout is trained on CIFAR-10 for 50 epochs with Adam in three variants: as is, with image augmentation (rotation, shifts, horizontal flip), and with batch normalisation.

## Results

These are the numbers saved in the notebooks' outputs. Nothing was re-run for this repository.

**Assignment 2.** The written answer in the notebook judges 0.1 or 0.5 the most suitable learning rate: 1 learns fast but can overshoot, and 0.01 is too slow for 50 iterations.

**Assignment 3.** Validation accuracy tops out near 50% because each digit is described by only four numbers.

| Model | Training loss | Training accuracy | Validation loss | Validation accuracy |
|---|---|---|---|---|
| 1 layer, 16 nodes | 1.874 | 0.343 | 1.866 | 0.345 |
| 1 layer, 64 nodes | 1.532 | 0.468 | 1.517 | 0.476 |
| 1 layer, 128 nodes | 1.448 | 0.488 | 1.435 | 0.489 |
| 2 layers, 128 and 16 nodes | 1.504 | 0.485 | 1.493 | 0.491 |
| 2 layers, 128 and 64 nodes | 1.445 | 0.493 | 1.434 | 0.495 |

**Assignment 4.** Two layers of 32 units at learning rate 0.01 had the lowest validation loss (0.407, accuracy 0.818). Retrained on training plus validation data, it scored 0.822 accuracy and 0.402 loss on the test set.

**Assignment 6.** Values are from the final epoch.

| Model | Training accuracy | Validation accuracy | Validation loss |
|---|---|---|---|
| Baseline CNN | 0.994 | 0.754 | 1.661 |
| With augmentation | 0.825 | 0.783 | 0.683 |
| With batch normalisation | 0.989 | 0.793 | 1.411 |

The baseline overfits heavily. Augmentation closes most of the gap between training and validation. Batch normalisation gives the highest validation accuracy but still overfits.

## How to run

```
pip install -r requirements.txt
jupyter notebook notebooks/
```

- The notebooks were written in Google Colab in late 2023 and use the Keras 2 API. Assignment 6 uses `ImageDataGenerator` and `ModelCheckpoint(save_format='tf')`, which may not work under Keras 3, so `requirements.txt` pins TensorFlow below 2.16.
- Assignments 3 and 6 download MNIST and CIFAR-10 through Keras.
- Assignment 4 needs `spotify_preprocessed.csv`, a course-provided file that is not included here. Its first cell mounts Google Drive and the load cell reads the file from a Drive path; change `file_path` to wherever you keep the file and skip the mount cell when running locally.

## Provenance and known issues

- Each notebook is the version that was submitted. The code and written answers were checked line by line against the PDF print of the notebook handed in for each assignment.
- Changes made for this repository: the title cells were rewritten, the Colab sharing links were removed, cell metadata was cleared, and the question prompts quoted as headings in assignments 2 and 3 were replaced with short headings. The per-epoch training logs were also removed from the outputs of assignments 3 and 6; the plots, final metric lines and result tables are kept. Code and written answers are unchanged.
- The assignments required methods taught in class, so the code follows the lecture examples closely. In assignment 2 the class and method names (`NeuralNetwork`, `sigmoid`, `forward_propagation`, `train`) were given in the handout. By a line-for-line text match against the lecture slides, 9 of 74 code lines in assignment 3, 20 of 107 in assignment 4 and 9 of 101 in assignment 6 also appear there.
- Assignment 3 never scores the test set, and its low accuracy comes from the four-feature input, not from the networks.
- Assignment 4 shuffles the data without a seed before a seeded split, and the weights are not seeded, so a re-run will not reproduce the numbers exactly.
- Assignment 6 saves the best checkpoint of each model but reports metrics from the final-epoch weights, and it does not score the test set. The batch-normalisation model also uses a different learning rate (0.01 against 0.001) and batch size (64 against 32), so it is not a like-for-like comparison with the other two.

## Licence

MIT, see `LICENSE`. The datasets are not included and have their own terms.
