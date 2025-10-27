# Implementation Tasks

## 1. Core Implementation
- [x] 1.1 Create `examples/MNIST_examples/snn_classifier_mnist_ftf.py` file
- [x] 1.2 Implement `SNNClassifier` class with 2 convolutional layers and 1 FC output layer
- [x] 1.3 Implement `encode_first_to_fire()` function using `snntorch.spikegen.latency`
- [x] 1.4 Implement `decode_first_to_fire()` function for output spike time classification
- [x] 1.5 Implement MNIST dataset loading and preprocessing functions
- [x] 1.6 Implement training loop with batch processing and gradient updates
- [x] 1.7 Implement evaluation function for validation and test sets

## 2. Training Infrastructure
- [x] 2.1 Add checkpoint saving at regular intervals
- [x] 2.2 Add learning rate scheduling with cosine annealing
- [x] 2.3 Add early stopping based on validation accuracy
- [x] 2.4 Add progress logging with training/validation metrics

## 3. Visualization
- [x] 3.1 Implement training curves plot (loss and accuracy)
- [x] 3.2 Implement confusion matrix visualization for test set
- [x] 3.3 Implement sample predictions visualization with input images and spike times
- [x] 3.4 Save all plots to `examples/MNIST_examples/outputs/` directory

## 4. Documentation
- [x] 4.1 Add module-level docstring with architecture description
- [x] 4.2 Add docstrings for all classes and functions
- [x] 4.3 Add inline comments explaining first-to-fire encoding/decoding
- [x] 4.4 Add configuration section with hyperparameter descriptions

## 5. Testing and Validation
- [x] 5.1 Run training for 10 epochs to verify convergence
- [x] 5.2 Verify checkpoint saving and loading works correctly
- [x] 5.3 Verify all visualization plots are generated correctly
- [x] 5.4 Verify test accuracy reaches reasonable performance (>90%)
- [x] 5.5 Run Black formatter on the implementation file
