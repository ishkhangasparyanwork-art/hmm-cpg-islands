import numpy as np
import gzip
import os
import csv
from collections import defaultdict
from numba import jit


@jit(nopython=True)
def logsumexp_2d_rows(a):
    rows, cols = a.shape
    res = np.zeros(rows)
    for i in range(rows):
        max_val = -np.inf
        for j in range(cols):
            if a[i, j] > max_val:
                max_val = a[i, j]
        
        if max_val == -np.inf:
            res[i] = -np.inf
        else:
            sum_exp = 0.0
            for j in range(cols):
                sum_exp += np.exp(a[i, j] - max_val)
            res[i] = np.log(sum_exp) + max_val
    return res

@jit(nopython=True)
def forward_numba(sequence, log_pi, log_A, log_B):
    T = sequence.shape[0]
    N = log_pi.shape[0]
    log_alpha = np.zeros((T, N))

    for i in range(N):
        log_alpha[0, i] = log_pi[i] + log_B[i, sequence[0]]
        
    for t in range(1, T):
        obs = sequence[t]
        for j in range(N):
            max_val = -np.inf
            for i in range(N):
                val = log_alpha[t-1, i] + log_A[i, j]
                if val > max_val:
                    max_val = val
            
            sum_exp = 0.0
            for i in range(N):
                sum_exp += np.exp((log_alpha[t-1, i] + log_A[i, j]) - max_val)
            
            log_trans = max_val + np.log(sum_exp)
            log_alpha[t, j] = log_trans + log_B[j, obs]
            
    return log_alpha

@jit(nopython=True)
def compute_baum_welch_stats_numba(sequence, log_pi, log_A, log_B, log_alpha):
    T = sequence.shape[0]
    N = log_pi.shape[0]
    K = log_B.shape[1]

    sum_gamma_for_B = np.full((N, K), -np.inf)
    sum_gamma_for_A = np.full(N, -np.inf)
    sum_xi_for_A = np.full((N, N), -np.inf)
    
    max_ll = -np.inf
    for i in range(N):
        if log_alpha[T-1, i] > max_ll:
            max_ll = log_alpha[T-1, i]
    
    sum_ll = 0.0
    for i in range(N):
        sum_ll += np.exp(log_alpha[T-1, i] - max_ll)
    log_likelihood = max_ll + np.log(sum_ll)

    log_beta_next = np.zeros(N) 

    last_obs = sequence[T-1]
    for i in range(N):
        log_gamma_T_i = log_alpha[T-1, i] - log_likelihood
        sum_gamma_for_B[i, last_obs] = np.logaddexp(sum_gamma_for_B[i, last_obs], log_gamma_T_i)

    for t in range(T - 2, -1, -1):
        obs_next = sequence[t+1]
        obs_curr = sequence[t]
        log_beta_curr = np.zeros(N)
        
        for i in range(N):
            max_val = -np.inf
            for j in range(N):
                val = log_A[i, j] + log_B[j, obs_next] + log_beta_next[j]
                if val > max_val:
                    max_val = val
            sum_exp = 0.0
            for j in range(N):
                sum_exp += np.exp((log_A[i, j] + log_B[j, obs_next] + log_beta_next[j]) - max_val)
            log_beta_curr[i] = max_val + np.log(sum_exp)

        for i in range(N):
            log_gamma_t_i = log_alpha[t, i] + log_beta_curr[i] - log_likelihood
            sum_gamma_for_B[i, obs_curr] = np.logaddexp(sum_gamma_for_B[i, obs_curr], log_gamma_t_i)
            sum_gamma_for_A[i] = np.logaddexp(sum_gamma_for_A[i], log_gamma_t_i)

            for j in range(N):
                log_xi_t_ij = (log_alpha[t, i] + log_A[i, j] + 
                               log_B[j, obs_next] + log_beta_next[j] - log_likelihood)
                sum_xi_for_A[i, j] = np.logaddexp(sum_xi_for_A[i, j], log_xi_t_ij)

        log_beta_next = log_beta_curr

    new_log_pi = np.zeros(N)
    for i in range(N):
        new_log_pi[i] = log_alpha[0, i] + log_beta_next[i] - log_likelihood

    return new_log_pi, sum_xi_for_A, sum_gamma_for_A, sum_gamma_for_B, log_likelihood

#GOOOODDD
def baum_welch_one_iteration(sequences, log_pi, log_A, log_B):
    log_alpha = forward_numba(sequences, log_pi, log_A, log_B)
    
    new_log_pi, sum_xi_A, sum_gamma_A, sum_gamma_B, log_ll = compute_baum_welch_stats_numba(
        sequences, log_pi, log_A, log_B, log_alpha
    )
    
    new_log_A = sum_xi_A - sum_gamma_A[:, None]
    sum_gamma_B_total = np.zeros(log_B.shape[0])
    for i in range(log_B.shape[0]):
        sum_gamma_B_total[i] = np.logaddexp.reduce(sum_gamma_B[i, :])
    
    raw_new_log_B = sum_gamma_B - sum_gamma_B_total[:, None]
    new_B = np.exp(raw_new_log_B)
    
    new_B[:, 4] = 0.0001 
    
    new_B = new_B / new_B.sum(axis=1, keepdims=True)
    new_log_B = np.log(new_B)

    return new_log_pi, new_log_A, new_log_B, log_ll

#BADDDD
# def baum_welch_one_iteration(sequences, log_pi, log_A, log_B):
#     log_alpha = forward_numba(sequences, log_pi, log_A, log_B)
    
#     new_log_pi, sum_xi_A, sum_gamma_A, sum_gamma_B, log_ll = compute_baum_welch_stats_numba(
#         sequences, log_pi, log_A, log_B, log_alpha
#     )
    
#     new_log_A = sum_xi_A - sum_gamma_A[:, None]
    
#     sum_gamma_B_total = np.zeros(log_B.shape[0])
#     for i in range(log_B.shape[0]):
#         sum_gamma_B_total[i] = np.logaddexp.reduce(sum_gamma_B[i, :])
        
#     new_log_B = sum_gamma_B - sum_gamma_B_total[:, None]

#     return new_log_pi, new_log_A, new_log_B, log_ll
    
@jit(nopython=True)
def viterbi_algorithm(sequence, log_pi, log_A, log_B):
    T = sequence.shape[0]
    N = log_pi.shape[0]
    log_delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=np.int32)
    
    for i in range(N):
        log_delta[0, i] = log_pi[i] + log_B[i, sequence[0]]
        
    for t in range(1, T):
        obs = sequence[t]
        for j in range(N):
            max_val = -np.inf
            best_prev = 0
            
            for i in range(N):
                val = log_delta[t-1, i] + log_A[i, j]
                if val > max_val:
                    max_val = val
                    best_prev = i
            
            log_delta[t, j] = max_val + log_B[j, obs]
            psi[t, j] = best_prev
            
    path = np.zeros(T, dtype=np.int32)
    max_final = -np.inf
    best_final = 0
    for i in range(N):
        if log_delta[T-1, i] > max_final:
            max_final = log_delta[T-1, i]
            best_final = i
            
    path[T-1] = best_final
    
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t+1]]

    return path


def read_fasta_sequence(filepath: str) -> str:
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return ""

    sequence_parts = []
    try:
        with gzip.open(filepath, 'rt') as f:
            for line in f:
                if line.startswith('>'):
                    continue
                sequence_parts.append(line.strip())
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return ""

    return "".join(sequence_parts).upper()

def map_sequences_to_integers(dna_sequence: str) -> np.array:
    mapping = str.maketrans({'A': '0', 'C': '1', 'G': '2', 'T': '3', 'N': '4'})
    result = np.array(list(map(int, dna_sequence.translate(mapping))))
    return result

def baum_welch_training(
    sequences: np.ndarray,
    log_pi_initial: np.ndarray,
    log_A_initial: np.ndarray,
    log_B_initial: np.ndarray,
    max_iterations: int,
    convergence_threshold: float = 1e-15
) -> tuple:
    
    current_log_pi = log_pi_initial.copy()
    current_log_A = log_A_initial.copy()
    current_log_B = log_B_initial.copy()

    log_likelihoods = []
    previous_log_likelihood = -np.inf

    print(f"Starting Baum-Welch training for a maximum of {max_iterations} iterations.")

    for i in range(max_iterations):
        new_log_pi, new_log_A, new_log_B, current_log_likelihood = baum_welch_one_iteration(
            sequences, current_log_pi, current_log_A, current_log_B
        )

        log_likelihoods.append(current_log_likelihood)

        if i > 0:
            improvement = current_log_likelihood - previous_log_likelihood
            if improvement < 0:
                print(f"WARNING: Log-likelihood decreased at iteration {i+1}.")
            
            if improvement < convergence_threshold:
                print(f"Convergence reached at iteration {i+1}. Improvement ({improvement:.6f}) < threshold.")
                break
        
        current_log_pi = new_log_pi
        current_log_A = new_log_A
        current_log_B = new_log_B
        previous_log_likelihood = current_log_likelihood

        print(f"Iteration {i+1}/{max_iterations}: Log-Likelihood = {current_log_likelihood:.4f}")

    else: 
        print(f"Maximum number of iterations ({max_iterations}) reached.")

    return current_log_pi, current_log_A, current_log_B, log_likelihoods

def read_cpg_islands(filepath: str) -> dict:
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return {}

    cpg_islands_by_chrom = defaultdict(list)
    try:
        with gzip.open(filepath, 'rt') as f:
            reader = csv.reader(f, delimiter='\t')
            for row in reader:
                if len(row) < 4:
                    continue
                chrom = row[1]       
                start = int(row[2]) 
                end = int(row[3])   
                cpg_islands_by_chrom[chrom].append((start, end))
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return {}

    for chrom in cpg_islands_by_chrom:
        cpg_islands_by_chrom[chrom].sort()

    return dict(cpg_islands_by_chrom)

def parse_annotation_file(filepath, sequence_length):
    all_islands = read_cpg_islands(filepath)
    if all_islands:
        print("Successfully loaded the CpG island data!")
        target_chrom = 'chr21'
        if target_chrom in all_islands:
            chr21_islands = all_islands[target_chrom]
            print(f"\nFound {len(chr21_islands)} CpG islands on {target_chrom}.")
            
            actual_values = np.ones(sequence_length)
            
            for start, end in chr21_islands:
                actual_values[start:end] = 0 
                
            return actual_values
        else:
            print(f"\nCould not find data for chromosome '{target_chrom}' in the file.")
    else:
        print("Failed to load CpG island data.")
    return None

def save_model_parameters(filepath: str, log_pi: np.ndarray, log_A: np.ndarray, log_B: np.ndarray, state_map: dict):
    pi = np.exp(log_pi)
    A = np.exp(log_A)
    B = np.exp(log_B)
    observation_map = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'N'}

    try:
        with open(filepath, 'w') as f:
            f.write("--- HMM Model Parameters ---\n\n")
            f.write("State Map:\n")
            for state_index, state_name in state_map.items():
                f.write(f"  State {state_index}: {state_name}\n")
            f.write("\n")

            f.write("Initial State Probabilities (pi):\n")
            for i in range(len(pi)):
                f.write(f"  P(start in {state_map[i]}) = {pi[i]:.6f}\n")
            f.write("\n")

            f.write("Transition Matrix (A):\n")
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    f.write(f"  P({state_map[j]} | {state_map[i]}) = {A[i, j]:.6f}\n")
            f.write("\n")

            f.write("Emission Matrix (B):\n")
            header = "           " + "   ".join([f"{observation_map[k]:>6s}" for k in range(B.shape[1])])
            f.write(header + "\n")
            f.write("-" * len(header) + "\n")
            for i in range(B.shape[0]):
                row_str = f"{state_map[i]:<10s} "
                for k in range(B.shape[1]):
                    row_str += f"{B[i, k]:>6.4f}  "
                f.write(row_str + "\n")
                
        print(f"Successfully saved model parameters to {filepath}")
    except Exception as e:
        print(f"Error: Could not save model parameters. {e}")

def save_evaluation_results(filepath: str, metrics: dict, ll_history: list):
    try:
        with open(filepath, 'w') as f:
            f.write("--- Experiment Results ---\n\n")
            f.write("Performance Metrics:\n")
            for metric_name, value in metrics.items():
                f.write(f"  {metric_name}: {value:.6f}\n")
            f.write("\n")

            f.write("Log-Likelihood Convergence History:\n")
            for i, ll in enumerate(ll_history):
                f.write(f"  Iteration {i+1}: {ll:.4f}\n")
        print(f"Successfully saved evaluation results to {filepath}")
    except Exception as e:
        print(f"Error: Could not save evaluation results. {e}")

def evaluate_performance(predicted_states: np.ndarray, true_states: np.ndarray) -> dict:
    if true_states is None:
        print("Cannot evaluate: Ground truth is missing.")
        return {}
        
    # 0 = CpG Island, 1 = Background
    predicted = (predicted_states == 0)
    true = (true_states == 0)

    tp = np.sum(predicted & true)
    tn = np.sum(~predicted & ~true)
    fp = np.sum(predicted & ~true)
    fn = np.sum(~predicted & true)

    accuracy = (tp + tn) / len(true)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "Accuracy": accuracy,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn
    }

    print("--- Performance Metrics ---")
    for name, value in metrics.items():
        print(f"  {name}: {value:,.4f}")
    
    return metrics


if __name__ == "__main__":
    
    print("--- Step 1: Loading and Processing Data ---")
    seq_filepath = 'data/chr21.fa.gz'
    dna_sequence = read_fasta_sequence(seq_filepath)
    
    if not dna_sequence:
        print("Exiting due to file loading error.")
    else:
        print(f"Sequence loaded. Total length: {len(dna_sequence):,}")
        integer_sequence = map_sequences_to_integers(dna_sequence)
        print("Sequence mapped to integers.")

    annot_filepath = 'data/cpgIslandExt.txt.gz'
    true_states = parse_annotation_file(annot_filepath, len(dna_sequence))
    print("Annotation file parsed.")
    
    print("\n--- Step 2: Initializing HMM Parameters ---")
    
    pi = np.array([0.01, 0.99]) 
    
    A = np.array([[0.9999, 0.0001], [0.001, 0.999]])
    
    B = np.array([[0.15, 0.35, 0.35, 0.15, 0.005],
                  [0.27, 0.23, 0.23, 0.27, 0.005]])
    
    B = B / B.sum(axis=1, keepdims=True)

    log_A = np.log(A)
    log_B = np.log(B)
    log_pi = np.log(pi)
    print("Initial parameters (log-space) created.")

    print("\n--- Step 3: Training the HMM using Baum-Welch (Numba Optimized) ---")
    
    max_iter = 10 
    
    final_log_pi, final_log_A, final_log_B, ll_history = baum_welch_training(
        integer_sequence,
        log_pi,
        log_A,
        log_B,
        max_iterations=max_iter
    )

    print("\n--- Training Complete ---")
    print("Final log Pi:\n", final_log_pi)
    print("\nFinal A (Transition Probabilities):\n", np.exp(final_log_A))
    print("\nFinal B (Emission Probabilities):\n", np.exp(final_log_B))

    print("\n--- Step 4: Predicting hidden states with Viterbi Algorithm ---")
    predicted_states = viterbi_algorithm(integer_sequence, final_log_pi, final_log_A, final_log_B)
    print("Prediction complete.")

    print("\n--- Step 5: Identifying States and Evaluating Performance ---")
    
    final_B = np.exp(final_log_B)
    gc_content_per_state = final_B[:, 1] + final_B[:, 2]
    cpg_state_index = np.argmax(gc_content_per_state)
    background_state_index = 1 - cpg_state_index

    print(f"Identifying states based on GC-content:")
    print(f"  State {cpg_state_index} identified as 'CpG Island'.")
    print(f"  State {background_state_index} identified as 'Background'.")
    
    aligned_predicted_states = np.ones_like(predicted_states) # Default to background
    aligned_predicted_states[predicted_states == cpg_state_index] = 0 
    
    performance_metrics = evaluate_performance(aligned_predicted_states, true_states)
    
    print("\n--- Step 6: Saving all results to files ---")
    
    model_filepath = "results/hmm_model_parameters.txt"
    results_filepath = "results/evaluation_results.txt"
    os.makedirs("results", exist_ok=True)
    
    state_map = {
        cpg_state_index: "CpG_Island",
        background_state_index: "Background"
    }
    
    save_model_parameters(model_filepath, final_log_pi, final_log_A, final_log_B, state_map)
    save_evaluation_results(results_filepath, performance_metrics, ll_history)
    
    print("\n--- Experiment Finished ---")