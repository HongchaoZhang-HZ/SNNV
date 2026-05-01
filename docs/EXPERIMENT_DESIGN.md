### Experiment Design Doc
## 5.1 Experimental Setup
All experiments are conducted on Spiking Neural Networks (SNNs) trained for image classification. As the primary baseline, we use a rate-coded SNN trained on the MNIST dataset, achieving approximately 98% test accuracy. The network follows a convolutional architecture with leaky integrate-and-fire (LIF) neurons and is simulated over (T = 25) discrete timesteps. This model is used for all single-dataset analyses, including robustness visualization and soundness evaluation.
For runtime analysis of models with different timesteps, we replicate the (rate-encoded) same architecture and train 5 different models with T = [5,10,25,50,100] steps, each with ~98% accuracy. 
For cross-dataset experiments, including PRSV and runtime ablations, we train equivalent architectures on CIFAR-10 and German Traffic Sign Recognition Benchmark (GTSRB), ensuring comparable model capacity, timestep configuration, and classification accuracy (≥90% for CIFAR-10 and ≥95% for GTSRB). For each dataset, both rate-coded and First-to-Fire (FTF) variants of the network are trained to enable direct comparison under identical conditions. Getting a high accuracy for FTF models will be a challenge and so this part of the design may be revised. 
5.2 Input Perturbation Model
All robustness evaluations are conducted under bounded pixel-wise perturbations. Given an input image (x), we select exactly 10 non-background pixels uniformly at random. A non-background pixel is defined as any pixel with intensity strictly greater than zero. For each selected pixel (i), we construct an independent interval perturbation of the form
\[
x_i \in [x_i - \epsilon,\; x_i + \epsilon]
\]  
while all other pixels remain fixed. Where benchmarking the perturbation amounts is relevant, we evaluate three perturbation magnitudes, (\epsilon \in {1/255,; 3/255,; 5/255}), corresponding to increasingly adversarial input regions. These perturbations define a low-dimensional hyper-rectangle in the input space, which is encoded as a StarSet and propagated using the reachability framework.

## 5.3 Encoding-Specific Reachability Analysis
The objective here is to demonstrate how identical input perturbations propagate differently under rate encoding and First-to-Fire (FTF) encoding.
For FTF encoding the output of interest is the spike time. Given bounded input perturbations, we propagate interval uncertainty through the membrane dynamics of each neuron in the hidden and output layers, tracking membrane potential trajectories over time. From these trajectories, we compute tight bounds on the earliest and latest possible spike times for each neuron, denoted as (t_{\min}) and (t_{\max}) using our reachability method. The reachable set in FTF networks is thus expressed in terms of temporal intervals, capturing the maximum/minimum timesteps when a neuron may fire under perturbed inputs.
For rate encoding, neurons may fire multiple times across the simulation window, and the output is defined as the average spike rate over (T) timesteps. Input perturbations are propagated through the network to compute bounds on cumulative spike counts, which are then normalized to obtain lower and upper bounds on firing rates. Therefore, the reachable set in rate-coded networks is expressed in terms of bounded spike rates rather than temporal events. This distinction forms the basis for all subsequent comparisons between encoding schemes. The output diagram will show how the hidden layer firing times 

## 5.4 Percentage of Robust Samples Verified (PRSV)
To quantify certified robustness, we compute the Percentage of Robust Samples Verified (PRSV) across multiple datasets. For each dataset (MNIST, CIFAR-10, and GTSRB), we randomly select 100 test samples that are correctly classified by the base model. For each selected image, we generate an input StarSet using the perturbation model described above, with 10 randomly selected non-background pixels and a fixed perturbation magnitude (\epsilon).
For each perturbed input set, we perform reachability analysis to compute output bounds for all classes, yielding intervals ([LB_c, UB_c]) for each class (c). A sample is certified as robust if and only if the lower bound of the true class exceeds the upper bounds of all other classes, i.e.,
$\[
LB_y > \max_{c \neq y} UB_c.
\]$
The PRSV score is then computed as the fraction of the 100 samples that satisfy this condition. This procedure is repeated independently for each value of (\epsilon), for both rate and FTF models, and across all datasets. The test will also be repeated with the implicit reachability method. Final table will have the form

 | Representation | Dataset  | RATE | FTF |
|----------------|----------|------|-----|
| explicit       | MNIST    |      |     |
|                | CIFAR10  |      |     |
|                | GTSRB    |      |     |
| implicit       | MNIST    |      |     |
|                | CIFAR10  |      |     |
|                | GTSRB    |      |     |
 

## 5.5 Runtime Ablation: Explicit vs. Implicit Representations
To evaluate the scalability of the verification framework, we conduct a runtime ablation comparing explicit and implicit StarSet representations. The explicit approach relies on vertex enumeration, where all corner points of the input perturbation set are propagated through the network, while the implicit approach maintains a symbolic representation of the reachable set using linear constraints.
For each dataset, encoding type (rate and FTF), and perturbation level, we use the same 100 samples selected for PRSV evaluation. Each sample is verified twice: once using the explicit method and once using the implicit method. For each run, we record the total verification time and whether the sample is certified robust. These results are aggregated to produce a table reporting both average runtime and PRSV for each combination of dataset, encoding, and representation type. This experiment isolates the trade-off between computational cost and scalability in reachability analysis.



## 5.6 Robust vs. Non-Robust Behavior Analysis (DONE)
Motivating example to show how non-robustness looks for the two different encoding types (ftf and rate)
To visualize the transition between robust and non-robust behavior, we conduct a controlled perturbation sweep on individual MNIST samples. For a given correctly classified image, we fix a set of 10 non-background pixels and gradually increase the perturbation magnitude $(\epsilon)$ from zero until the robustness condition is violated.
At each perturbation level, we compute the reachable output bounds ([LB_c, UB_c]) for all classes. The sample is considered robust as long as the true class maintains dominance under the bound condition. Once this condition fails, the sample is classified as non-robust. By recording the output bounds at each step, we obtain a precise characterization of how uncertainty in the input propagates to decision boundaries. These results are visualized by plotting the evolution of class-wise bounds as a function of $(\epsilon)$, clearly illustrating the point at which misclassification becomes possible. 

## 5.7 Soundness of Over-Approximation
To empirically validate the soundness of the StarSet-based reachability method, we compare symbolic bounds against concrete executions. 
For a randomly selected MNIST sample, we first construct an input StarSet under a fixed perturbation $(\epsilon)$ and compute reachable bounds at every layer of the network, including all hidden layers and the output layer.
We then generate (N = 1000) perturbed inputs by uniformly sampling from the input hyper-rectangle defined by the perturbation bounds. Each sampled input is passed through the network, and the resulting activations at each layer are recorded. For every neuron at every layer, we verify that all sampled activations lie within the corresponding symbolic and explicit bounds computed by the reachability methods. This procedure provides empirical evidence that the over-approximation is sound, i.e., that all concrete executions are contained within the computed reachable sets. The results are visualized by plotting sampled activations alongside the symbolic bounds for each layer. 
