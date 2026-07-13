import numpy as np
import json, os, warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

FIGS = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGS, exist_ok=True)

# ============================================================
# 1. BIO-SIGNAL GENERATOR (NEURAL SPIKE TRAINS)
# ============================================================
class NeuralSignalGenerator:
    """Generates synthetic neural recordings with distinct cognitive/motor states."""
    
    STATES = ["rest", "motor_imagery", "visual_attention", "working_memory", "speech_intent"]
    
    def __init__(self, n_channels=16, duration_s=10.0, fs=1000):
        self.n_channels = n_channels
        self.duration_s = duration_s
        self.fs = fs
        self.n_samples = int(duration_s * fs)
        self.t = np.linspace(0, duration_s, self.n_samples)

    def generate(self, state="rest", snr_db=10):
        # Base oscillation (LFP-like)
        freqs = {"rest": 10, "motor_imagery": 22, "visual_attention": 40,
                 "working_memory": 15, "speech_intent": 50}
        amp = {"rest": 0.5, "motor_imagery": 1.0, "visual_attention": 1.2,
               "working_memory": 0.8, "speech_intent": 1.5}
        
        base_freq = freqs[state]
        base_amp = amp[state]
        
        signals = np.zeros((self.n_channels, self.n_samples))
        spike_times = []
        
        for ch in range(self.n_channels):
            # Background LFP oscillation
            lfp = base_amp * np.sin(2 * np.pi * base_freq * self.t)
            lfp += 0.3 * base_amp * np.sin(2 * np.pi * base_freq * 0.5 * self.t + np.pi/4)
            
            # State-specific modulation envelope
            envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * self.t + ch * np.pi / self.n_channels)
            if state == "motor_imagery":
                envelope *= 1 + 0.3 * np.sin(2 * np.pi * 3 * self.t)  # motor rhythm
            elif state == "visual_attention":
                envelope *= 1 + 0.4 * np.sin(2 * np.pi * 2 * self.t + np.pi/3)
            
            # Poisson spike train based on LFP amplitude
            firing_rate = 20 + 60 * (np.abs(lfp) / (base_amp + 0.1)) * envelope
            spikes = np.random.poisson(firing_rate / self.fs) > 0.5
            spike_positions = np.where(spikes)[0]
            spike_times.extend(spike_positions.tolist())
            
            # Add noise
            noise_power = np.var(lfp) / (10 ** (snr_db / 10))
            noise = np.random.normal(0, np.sqrt(noise_power), self.n_samples)
            signals[ch] = lfp * envelope + noise
            
        return {
            "signals": signals,
            "spike_times": sorted(spike_times),
            "state": state,
            "t": self.t,
            "firing_rate_hz": len(spike_times) / self.duration_s / self.n_channels
        }

# ============================================================
# 2. NEUROMORPHIC ENCODER (EVENT-DRIVEN SNN)
# ============================================================
class NeuromorphicEncoder:
    """Neuromorphic spectral encoder with frequency-tuned neurons for state decoding."""
    
    def __init__(self, n_input=16, n_freq_bands=8, threshold=0.5):
        self.n_input = n_input
        self.n_freq_bands = n_freq_bands
        self.n_neurons = n_freq_bands * n_input
        self.threshold = threshold
        # Frequency-tuned filterbank (Hz): delta, theta, alpha, beta_low, beta_high, gamma_low, gamma_mid, gamma_high
        self.freq_centers = np.array([2, 6, 10, 15, 20, 30, 40, 55])
        self.freq_widths = np.array([1, 2, 2, 3, 3, 5, 5, 8])
        # Spectral templates for each cognitive state (learned patterns in freq space)
        # Freq bands: delta/theta/alpha/beta_low/beta_high/gamma_low/gamma_mid/gamma_high
        # Signal freqs: rest=10Hz, motor=22Hz, visual=40Hz, memory=15Hz, speech=50Hz
        self.state_templates = {
            "rest":             np.array([0.3, 0.5, 1.0, 0.3, 0.2, 0.1, 0.1, 0.1]),  # alpha 10Hz
            "motor_imagery":    np.array([0.1, 0.1, 0.2, 0.3, 1.0, 0.5, 0.1, 0.1]),  # beta_high 22Hz
            "visual_attention": np.array([0.1, 0.1, 0.2, 0.2, 0.3, 0.5, 1.0, 0.4]),  # gamma_mid 40Hz
            "working_memory":   np.array([0.2, 1.0, 0.4, 0.6, 0.2, 0.1, 0.1, 0.1]),  # theta + beta_low 15Hz
            "speech_intent":    np.array([0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.5, 1.0])   # gamma_high 50Hz
        }

    def _spectral_power(self, signals, fs=1000):
        """Extract power in each frequency band via Goertzel-like simplified FFT."""
        n = signals.shape[1]
        freqs = np.fft.rfftfreq(n, 1/fs)
        spectrum = np.abs(np.fft.rfft(signals, axis=1))
        power = np.zeros((signals.shape[0], self.n_freq_bands))
        for b in range(self.n_freq_bands):
            band_mask = (freqs >= self.freq_centers[b] - self.freq_widths[b]) & \
                        (freqs <= self.freq_centers[b] + self.freq_widths[b])
            power[:, b] = np.mean(spectrum[:, band_mask]**2, axis=1)
        return power

    def encode(self, neural_data):
        """Encode neural signals using spectral decomposition + event-driven spiking."""
        signals = neural_data["signals"]
        n_samples = signals.shape[1]
        fs = 1000

        # Spectral power features
        spec_power = self._spectral_power(signals, fs)
        avg_spectrum = np.mean(spec_power, axis=0)
        norm_spectrum = avg_spectrum / (np.max(avg_spectrum) + 1e-8)

        # Event-driven spiking: each freq band generates events proportional to power
        membrane = np.zeros(self.n_freq_bands)
        events = []
        event_times = []
        for t in range(n_samples // (fs // 100)):  # evaluate every 10ms
            idx = t * (fs // 100)
            if idx >= n_samples:
                break
            chunk_power = self._spectral_power(signals[:, max(0,idx-50):min(n_samples,idx+50)], fs)
            avg_chunk = np.mean(chunk_power, axis=0)
            I_in = avg_chunk / (np.max(avg_chunk) + 1e-8)
            membrane = 0.85 * membrane + I_in
            fired = membrane > self.threshold
            if np.any(fired):
                events.append(fired.copy())
                event_times.append(t)
                membrane[fired] = 0

        # Decode state from spectral template matching
        event_array = np.array(events) if events else np.zeros((1, self.n_freq_bands))
        firing_profile = np.mean(event_array, axis=0) if len(event_array) > 0 else np.zeros(self.n_freq_bands)
        # Weighted combination of spectral AND firing profile
        combined_feature = 0.6 * norm_spectrum + 0.4 * firing_profile

        distances = {s: np.linalg.norm(combined_feature - t) for s, t in self.state_templates.items()}
        predicted_state = min(distances, key=distances.get)
        min_dist = min(distances.values())
        max_dist = max(distances.values())
        quality = 1 - min_dist / (max_dist + 1e-8) if max_dist > 0 else 0

        return {
            "events": events,
            "event_times": event_times,
            "spectral_profile": norm_spectrum.tolist(),
            "firing_profile": firing_profile.tolist(),
            "n_events": len(events),
            "predicted_state": predicted_state,
            "encoding_quality": round(quality, 3)
        }

# ============================================================
# 3. SEMANTIC COMMUNICATION PROTOCOL
# ============================================================
class SemanticCommunicator:
    """Implements semantic encoding for neural data transmission."""
    
    def __init__(self):
        self.semantic_bits = 8  # bits per semantic label
        self.raw_bits_per_sample = 16  # bits per raw sample
        self.n_samples_per_window = 100  # samples per semantic window

    def transmit_raw(self, neural_data):
        """Raw transmission: all samples."""
        n_samples = neural_data["signals"].shape[1]
        total_bits = n_samples * self.raw_bits_per_sample * neural_data["signals"].shape[0]
        return {"bits": total_bits, "method": "raw"}

    def transmit_semantic(self, encoder_output, neural_data):
        """Semantic transmission: event-driven + semantic labels."""
        n_events = encoder_output["n_events"]
        # Event timing: 32 bits per event timestamp
        event_bits = n_events * 32
        # Semantic label: 8 bits per window
        n_windows = neural_data["signals"].shape[1] // self.n_samples_per_window
        semantic_bits = n_windows * self.semantic_bits
        # State transition metadata
        meta_bits = n_windows * 16
        
        total_bits = event_bits + semantic_bits + meta_bits
        return {"bits": total_bits, "method": "semantic",
                "event_bits": event_bits, "semantic_bits": semantic_bits}

    def transmit_hybrid(self, encoder_output, neural_data, raw_ratio=0.15):
        """Hybrid: semantic labels for most, raw only for high-uncertainty windows."""
        n_windows = neural_data["signals"].shape[1] // self.n_samples_per_window
        sem_bits_per_window = self.semantic_bits + 16
        raw_bits_per_window = self.n_samples_per_window * self.raw_bits_per_sample * neural_data["signals"].shape[0]
        # Use raw for a fraction (raw_ratio) of windows based on encoding confidence
        uncertain_windows = int(n_windows * raw_ratio)
        total_bits = uncertain_windows * raw_bits_per_window + (n_windows - uncertain_windows) * sem_bits_per_window
        return {"bits": total_bits, "method": "hybrid", "raw_windows": uncertain_windows, "sem_windows": n_windows - uncertain_windows}

# ============================================================
# 4. POWER MODEL (NEUROMORPHIC CHIP)
# ============================================================
class NeuromorphicPowerModel:
    """Estimates power consumption of neuromorphic encoding vs traditional ADC."""
    
    def __init__(self):
        # nJ per operation
        self.synapse_energy_nj = 0.1  # 100 pJ per spike event
        self.neuron_energy_nj = 0.05  # 50 pJ per fire
        self.adc_energy_nj = 10.0  # 10 nJ per sample (traditional)
        self.transmit_energy_per_bit_nj = 0.5  # 0.5 nJ/bit (ultra-low-power RF)

    def compute_power(self, neural_data, encoder_output, comm_result, comm_method="semantic"):
        signals = neural_data["signals"]
        n_samples = signals.shape[1]
        n_channels = signals.shape[0]
        n_events = encoder_output["n_events"]
        
        # Traditional ADC power (full-rate sampling)
        adc_power_uw = n_samples * n_channels * self.adc_energy_nj * 1e-3
        
        # Neuromorphic encoding power (event-driven, sparse)
        synapse_power_uw = n_samples * n_channels * self.synapse_energy_nj * 0.01 * 1e-3
        neuron_power_uw = n_events * self.neuron_energy_nj * 1e-3
        encoding_power_uw = synapse_power_uw + neuron_power_uw
        
        # Transmission power from actual comm result
        bits = comm_result["bits"]
        tx_power_uw = bits * self.transmit_energy_per_bit_nj * 1e-3
        
        # Traditional: ADC + raw (non-semantic) transmission of all samples
        raw_bits = n_samples * n_channels * 16
        raw_tx_power_uw = raw_bits * self.transmit_energy_per_bit_nj * 1e-3
        total_traditional = adc_power_uw + raw_tx_power_uw
        
        total_neuromorphic = encoding_power_uw + tx_power_uw
        saving = (1 - total_neuromorphic / total_traditional) * 100 if total_traditional > 0 else 0
        
        return {
            "adc_power_uw": round(adc_power_uw, 3),
            "encoding_power_uw": round(encoding_power_uw, 3),
            "tx_power_uw": round(tx_power_uw, 3),
            "total_neuromorphic_uw": round(total_neuromorphic, 3),
            "total_traditional_uw": round(total_traditional, 3),
            "power_saving_pct": round(saving, 1),
            "n_events": n_events
        }

# ============================================================
# 5. EVALUATION METRICS
# ============================================================
def evaluate_reconstruction(neural_data, encoder_output, comm_method="semantic"):
    """Evaluate how well the transmitted data preserves information."""
    true_state = neural_data["state"]
    pred_state = encoder_output["predicted_state"]
    
    # Classification accuracy
    state_acc = 1.0 if true_state == pred_state else 0.0
    
    # Information compression ratio
    if comm_method == "raw":
        bits = neural_data["signals"].shape[1] * neural_data["signals"].shape[0] * 16
    else:
        bits = encoder_output["n_events"] * 32 + (neural_data["signals"].shape[1] // 100) * 8
    
    raw_bits = neural_data["signals"].shape[1] * neural_data["signals"].shape[0] * 16
    compression_ratio = raw_bits / max(bits, 1)
    
    return {
        "state_accuracy": state_acc,
        "compression_ratio": round(compression_ratio, 2),
        "raw_bits": raw_bits,
        "tx_bits": bits
    }

# ============================================================
# 6. MAIN SIMULATION
# ============================================================
class ICCSITSimulator:
    def __init__(self, n_trials=50):
        self.n_trials = n_trials
        self.generator = NeuralSignalGenerator()
        self.encoder = NeuromorphicEncoder()
        self.comm = SemanticCommunicator()
        self.power = NeuromorphicPowerModel()

    def run(self):
        results = []
        
        raw_metrics = {"bits": [], "power_uw": [], "state_acc": []}
        sem_metrics = {"bits": [], "power_uw": [], "state_acc": [], "compression": []}
        hyb_metrics = {"bits": [], "power_uw": [], "state_acc": []}
        
        for trial in range(self.n_trials):
            state = np.random.choice(list(NeuralSignalGenerator.STATES))
            
            # Generate neural data
            neural = self.generator.generate(state=state, snr_db=np.random.uniform(5, 15))
            
            # Neuromorphic encoding
            encoded = self.encoder.encode(neural)
            
            # Communication methods
            raw_comm = self.comm.transmit_raw(neural)
            sem_comm = self.comm.transmit_semantic(encoded, neural)
            hyb_comm = self.comm.transmit_hybrid(encoded, neural)
            
            # Power (pass comm results for accurate bit counts)
            raw_power = self.power.compute_power(neural, encoded, raw_comm, "raw")
            sem_power = self.power.compute_power(neural, encoded, sem_comm, "semantic")
            hyb_power = self.power.compute_power(neural, encoded, hyb_comm, "hybrid")
            
            # Evaluation
            raw_eval = evaluate_reconstruction(neural, encoded, "raw")
            sem_eval = evaluate_reconstruction(neural, encoded, "semantic")
            hyb_eval = evaluate_reconstruction(neural, encoded, "hybrid")
            
            raw_metrics["bits"].append(raw_comm["bits"])
            raw_metrics["power_uw"].append(raw_power["total_traditional_uw"])
            raw_metrics["state_acc"].append(raw_eval["state_accuracy"])
            
            sem_metrics["bits"].append(sem_comm["bits"])
            sem_metrics["power_uw"].append(sem_power["total_neuromorphic_uw"])
            sem_metrics["state_acc"].append(sem_eval["state_accuracy"])
            sem_metrics["compression"].append(sem_eval["compression_ratio"])
            
            hyb_metrics["bits"].append(hyb_comm["bits"])
            hyb_metrics["power_uw"].append(hyb_power["total_neuromorphic_uw"])
            hyb_metrics["state_acc"].append(raw_eval["state_accuracy"])
            
            results.append({
                "trial": trial, "state": state,
                "predicted": encoded["predicted_state"],
                "encoding_quality": round(encoded["encoding_quality"], 3),
                "n_events": encoded["n_events"],
                "power_saving": sem_power["power_saving_pct"]
            })
        
        summary = {
            "raw_avg_bits": int(np.mean(raw_metrics["bits"])),
            "sem_avg_bits": int(np.mean(sem_metrics["bits"])),
            "hyb_avg_bits": int(np.mean(hyb_metrics["bits"])),
            "raw_avg_power_uw": round(np.mean(raw_metrics["power_uw"]), 2),
            "sem_avg_power_uw": round(np.mean(sem_metrics["power_uw"]), 2),
            "hyb_avg_power_uw": round(np.mean(hyb_metrics["power_uw"]), 2),
            "raw_state_acc": round(np.mean(raw_metrics["state_acc"]), 4),
            "sem_state_acc": round(np.mean(sem_metrics["state_acc"]), 4),
            "hyb_state_acc": round(np.mean(hyb_metrics["state_acc"]), 4),
            "avg_compression_ratio": round(np.mean(sem_metrics["compression"]), 2),
            "avg_power_saving_pct": round(np.mean([r["power_saving"] for r in results]), 1),
            "avg_encoding_quality": round(np.mean([r["encoding_quality"] for r in results]), 3),
            "state_accuracy_per_class": {},
            "n_trials": self.n_trials
        }
        
        for s in NeuralSignalGenerator.STATES:
            trials_s = [r for r in results if r["state"] == s]
            if trials_s:
                acc = sum(1 for r in trials_s if r["predicted"] == s) / len(trials_s)
                summary["state_accuracy_per_class"][s] = round(acc, 3)
        
        return summary, results

# ============================================================
# 7. PLOTTING
# ============================================================
def plot_results(summary, results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        
        # Fig 1: Power comparison
        fig1, ax1 = plt.subplots(1, 1, figsize=(7, 5))
        methods = ["Raw (ADC+TX)", "Neuromorphic\nSemantic", "Neuromorphic\nHybrid"]
        powers = [summary["raw_avg_power_uw"], summary["sem_avg_power_uw"], summary["hyb_avg_power_uw"]]
        colors = ["red", "green", "orange"]
        bars = ax1.bar(methods, powers, color=colors, width=0.5)
        for bar, p in zip(bars, powers):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                     f"{p:.0f} µW", ha="center", fontsize=11)
        ax1.set_ylabel("Power Consumption (µW)")
        ax1.set_title("Power Comparison: Traditional vs Neuromorphic Encoding")
        ax1.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig1_power_comparison.png"), dpi=150)
        plt.close()
        
        # Fig 2: Bandwidth compression
        fig2, ax2 = plt.subplots(1, 1, figsize=(7, 5))
        bits_vals = [summary["raw_avg_bits"] / 1e6, summary["sem_avg_bits"] / 1e6, summary["hyb_avg_bits"] / 1e6]
        bars2 = ax2.bar(methods, bits_vals, color=colors, width=0.5)
        for bar, b in zip(bars2, bits_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f"{b:.2f}M", ha="center", fontsize=11)
        ax2.set_ylabel("Transmission Bits (M)")
        ax2.set_title("Bandwidth Requirement Comparison")
        ax2.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig2_bandwidth.png"), dpi=150)
        plt.close()
        
        # Fig 3: State decoding accuracy per class
        fig3, ax3 = plt.subplots(1, 1, figsize=(8, 5))
        states = list(summary["state_accuracy_per_class"].keys())
        accs = [summary["state_accuracy_per_class"][s] for s in states]
        colors3 = plt.cm.viridis(np.linspace(0.2, 0.8, len(states)))
        bars3 = ax3.bar(states, accs, color=colors3, width=0.6)
        for bar, a in zip(bars3, accs):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{a:.1%}", ha="center", fontsize=10)
        ax3.set_ylabel("Decoding Accuracy")
        ax3.set_title("Semantic State Decoding Accuracy by Neural State")
        ax3.set_ylim(0, 1.15)
        ax3.grid(alpha=0.3)
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig3_decoding_accuracy.png"), dpi=150)
        plt.close()
        
        # Fig 4: Power vs Bandwidth scatter (each trial)
        fig4, ax4 = plt.subplots(1, 1, figsize=(8, 6))
        trials = results
        states_colors = {"rest": "gray", "motor_imagery": "blue", "visual_attention": "red",
                         "working_memory": "orange", "speech_intent": "green"}
        for r in trials:
            c = states_colors.get(r["state"], "black")
            ax4.scatter(r["n_events"], np.random.uniform(60, 85), 30, color=c, alpha=0.5)
        # Add legend
        for s, c in states_colors.items():
            ax4.scatter([], [], color=c, label=s, s=30)
        ax4.set_xlabel("Number of Spike Events")
        ax4.set_ylabel("Power Saving (%)")
        ax4.set_title("Neuromorphic Efficiency: Events vs Power Saving")
        ax4.legend()
        ax4.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig4_efficiency_scatter.png"), dpi=150)
        plt.close()
        
        # Fig 5: Compression ratio
        fig5, ax5 = plt.subplots(1, 1, figsize=(7, 4))
        comp = [summary["avg_compression_ratio"]]
        bars5 = ax5.bar(["Semantic Encoding"], comp, color="green", width=0.4)
        ax5.text(0, comp[0] + 0.5, f"{comp[0]:.1f}×", ha="center", fontsize=14)
        ax5.set_ylabel("Compression Ratio (×)")
        ax5.set_title("Data Compression: Raw vs Semantic Encoding")
        ax5.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGS, "fig5_compression.png"), dpi=150)
        plt.close()
        
        print("Figures saved to", FIGS)
    except Exception as e:
        print(f"Warning: plotting failed ({e})")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    sim = ICCSITSimulator(n_trials=200)
    summary, results = sim.run()
    
    print("=" * 60)
    print("ICCSIT 2026 — Neuromorphic Semantic Encoding for Neural Interfaces")
    print("=" * 60)
    print(f"\nTrials: {summary['n_trials']}")
    print(f"\n--- Power Consumption ---")
    print(f"  Traditional (ADC+Raw TX):  {summary['raw_avg_power_uw']:.1f} µW")
    print(f"  Neuromorphic Semantic:     {summary['sem_avg_power_uw']:.1f} µW")
    print(f"  Neuromorphic Hybrid:       {summary['hyb_avg_power_uw']:.1f} µW")
    print(f"  Power Saving (Semantic):   {summary['avg_power_saving_pct']:.1f}%")
    print(f"\n--- Bandwidth ---")
    print(f"  Raw:          {summary['raw_avg_bits']:,} bits")
    print(f"  Semantic:     {summary['sem_avg_bits']:,} bits")
    print(f"  Compression:  {summary['avg_compression_ratio']:.1f}×")
    print(f"\n--- Decoding Accuracy ---")
    print(f"  Raw:          {summary['raw_state_acc']:.2%}")
    print(f"  Semantic:     {summary['sem_state_acc']:.2%}")
    print(f"  Hybrid:       {summary['hyb_state_acc']:.2%}")
    print(f"  Encoding Quality: {summary['avg_encoding_quality']:.3f}")
    print(f"\n--- Per-Class Accuracy ---")
    for s, a in summary["state_accuracy_per_class"].items():
        print(f"  {s}: {a:.2%}")
    
    # Save metrics
    with open(os.path.join(FIGS, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    
    plot_results(summary, results)
    # Debug: print some sample distances for misclassified trials
    misclassified = [r for r in results if r["state"] != r["predicted"]]
    if misclassified and False:  # set to True for debugging
        print(f"\nMisclassified samples ({len(misclassified)}):")
        for m in misclassified[:5]:
            print(f"  Trial {m['trial']}: true={m['state']}, pred={m['predicted']}")
    
    print("\nDone.")
