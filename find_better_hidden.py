"""
Find 4 hidden neurons with diverse spike times AND traces that don't go deeply negative.
Prefer neurons whose membrane trace stays above -2 throughout.
"""
import numpy as np

data = np.load("refined_neurons_data.npz")
mem1_flat = data["mem1_flat"]  # (25, 6912)
spk1_flat = data["spk1_flat"]  # (25, 6912)
hidden_spike_times = data["hidden_spike_times"]
T = 25

mem_peak = mem1_flat.max(axis=0)
mem_min = mem1_flat.min(axis=0)
mem_std = mem1_flat.std(axis=0)

# Filter: trace minimum > -3 (not deeply negative)
reasonable = np.where(mem_min > -3)[0]
print(f"Neurons with trace min > -3: {len(reasonable)} of {len(mem_min)}")

# Categorize
def find_group(spike_times, indices, t_lo, t_hi, label):
    grp = indices[(spike_times[indices] >= t_lo) & (spike_times[indices] <= t_hi)]
    print(f"\n{label} (t={t_lo}-{t_hi}): {len(grp)} neurons")
    # Sort by most visible trace (high peak, moderate std)
    scores = mem_peak[grp] * mem_std[grp]
    top = grp[np.argsort(scores)[::-1][:10]]
    for h in top:
        trace = mem1_flat[:, h]
        ch = h // (24*24); r = (h % (24*24)) // 24; c = (h % (24*24)) % 24
        print(f"  idx={h:5d}, ch={ch}, (r={r},c={c}), spike_t={spike_times[h]:.0f}, peak={mem_peak[h]:.3f}, min={trace.min():.3f}, std={mem_std[h]:.4f}")
    return top

h_early = find_group(hidden_spike_times, reasonable, 1, 5, "Early (t=1-5)")
h_mid = find_group(hidden_spike_times, reasonable, 8, 16, "Mid (t=8-16)")
h_late_fire = find_group(hidden_spike_times, reasonable, 17, T, "Late-fire (t=17-25)")
h_nofire = np.where((hidden_spike_times > T) & (mem_min > -3))[0]
print(f"\nNo-fire with min>-3: {len(h_nofire)}")
scores_nf = mem_std[h_nofire]
top_nf = h_nofire[np.argsort(scores_nf)[::-1][:10]]
for h in top_nf:
    trace = mem1_flat[:, h]
    ch = h // (24*24); r = (h % (24*24)) // 24; c = (h % (24*24)) % 24
    print(f"  idx={h:5d}, ch={ch}, (r={r},c={c}), spike_t={hidden_spike_times[h]:.0f}, peak={mem_peak[h]:.3f}, min={trace.min():.3f}, std={mem_std[h]:.4f}")

# Print traces for top candidates
print("\n=== Traces for top early candidates ===")
for h in h_early[:3]:
    print(f"  idx={h}: {mem1_flat[:, h].round(3).tolist()}")

print("\n=== Traces for top mid candidates ===")
for h in h_mid[:3]:
    print(f"  idx={h}: {mem1_flat[:, h].round(3).tolist()}")

print("\n=== Traces for top late-fire candidates ===")
for h in h_late_fire[:3]:
    print(f"  idx={h}: {mem1_flat[:, h].round(3).tolist()}")

print("\n=== Traces for top no-fire candidates ===")
for h in top_nf[:3]:
    print(f"  idx={h}: {mem1_flat[:, h].round(3).tolist()}")
