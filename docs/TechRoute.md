## What we are verifying
1. Input-outpu relationship of the SNN model
2. Layer-wise output of the SNN model

## Analysis
### Input-output relationship of the SNN model
We need to know the spiking pattern
A widely accepted way is
1. Sample over the entire input space
   1. Sample can be sparse
   2. Sample can have efficiency issue (does not scale) 
2. Add adversarial purtabation to each sample
   1. Interval Bound Propagation (IBP)
   2. CROWN
3. Approximate the output region 

## Analysis on Novelty

### Idea 1: Auto-LiRPA analysis
We can translate problem into an Auto-LiRPA problem (core part of α-β CROWN)
#### Pros:
1. We can leverage the existing tools
2. GPU ready
3. Overapproximation (completeness)
#### Cons:
1. Does not scale to large networks
2. Overapproximation 
3. Overlooked the power of exact analysis 

### Idea 2: Decomposition analysis
The decomposition analysis is to break the SNN down layer by layer, and analyze each layer separately.
#### Pros:
1. Scales to large networks
2. Exact analysis (sound and complete)
3. Leverage the power of existing tools (MILP, SMT, etc)
#### Cons:
1. May not be able to handle complex layers (e.g., BatchNorm, LSTM)
2. May not be able to handle complex properties (e.g., temporal properties)

