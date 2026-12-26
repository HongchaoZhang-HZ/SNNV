SNNV
====

.. raw:: html

   <div class="hero-banner">
     <h2 style="color:inherit;margin:0 0 .5rem;font-size:clamp(1.35rem,3vw,1.9rem);line-height:1.2">Robustness Verification of First-to-Fire Spiking Neural Networks</h2>
     <p>Accepted at TACAS 2027</p>
     <p>Aarij Atiq, Samuel Sasaki, Ben Wooding, Meiyi Ma, Ahmad F. Taha,
        Taylor T. Johnson, and Hongchao Zhang<br>Vanderbilt University</p>
     <p>Can a small change to an image change which output neuron fires first?
        SNNV uses spiking star sets to check whether the same class wins for
        every input in a specified region.</p>
     <p style="display:flex;flex-wrap:wrap;gap:.4rem 1.5rem">
        <a href="setup.html" style="color:inherit">Run the MNIST example</a>
        <a href="https://github.com/HongchaoZhang-HZ/SNNV" style="color:inherit">View code on GitHub</a></p>
     <div class="hero-badges">
       <span class="hero-badge">Python 3.13+</span>
       <span class="hero-badge">PyTorch / snnTorch</span>
       <span class="hero-badge">Star-set reachability</span>
       <span class="hero-badge">HiGHS LP</span>
       <span class="hero-badge">MNIST / F-MNIST / CIFAR-10 / GTSRB</span>
     </div>
   </div>

   <div class="feature-grid">
     <a class="feature-card" href="core_idea.html">
       <div class="feature-card-icon icon-blue">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
       </div>
       <div class="feature-card-title">The Core Idea</div>
       <div class="feature-card-desc">Follow one pixel through the example in Figure 1 and see when the verifier needs to split by spike time.</div>
     </a>
     <a class="feature-card" href="spike_star.html">
       <div class="feature-card-icon icon-purple">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>
       </div>
       <div class="feature-card-title">How Spiking Star Sets Work</div>
       <div class="feature-card-desc">Generalized star sets, F2F encoding, spike patterns, effective synapses, affine propagation, adaptive latency splitting.</div>
     </a>
     <a class="feature-card" href="playground.html">
       <div class="feature-card-icon icon-orange">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>
       </div>
       <div class="feature-card-title">Interactive Playground</div>
       <div class="feature-card-desc">Drag the input star (box or zonotope); watch the latency cells, membrane envelopes, score enclosure, and robustness verdict update live.</div>
     </a>
     <a class="feature-card" href="results.html">
       <div class="feature-card-icon icon-green">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/></svg>
       </div>
       <div class="feature-card-title">Benchmark Results</div>
       <div class="feature-card-desc">Explore the single-hidden-layer cases from Table 1 across four datasets and the two MNIST baselines.</div>
     </a>
     <a class="feature-card" href="setup.html">
       <div class="feature-card-icon icon-blue">
         <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
       </div>
       <div class="feature-card-title">Getting Started</div>
       <div class="feature-card-desc">Install with uv, check the verifier offline, and run a one-image MNIST example.</div>
     </a>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 1

   core_idea
   spike_star
   playground
   results
   setup
