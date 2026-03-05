# CpG Island Detection using HMM
[📊 View the Project Presentation](https://ishkhangasparyanwork-art.github.io/hmm-cpg-islands/)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Numba](https://img.shields.io/badge/Numba-Accelerated-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A high-performance implementation of a Hidden Markov Model (HMM) to detect CpG islands in genomic sequences (specifically Chromosome 21). This project implements the **Baum-Welch algorithm** for unsupervised training and the **Viterbi algorithm** for decoding hidden states, optimized with **Numba** for C-like speeds.

## 🧬 Background

CpG islands are regions of the genome with a high frequency of Cytosine-Guanine dinucleotides. They are often associated with gene promoters and are functionally distinct from the rest of the genome. 

This project models the genome using two hidden states:
1.  **CpG Island:** High GC content, different transition probabilities.
2.  **Background:** Lower GC content.

## 🚀 Features

*   **Numba Optimization:** Computationally intensive steps (Forward, Backward, Viterbi) are JIT-compiled using `@jit(nopython=True)`, resulting in significant speedups over standard Python loops.
*   **Log-Space Arithmetic:** All probability calculations are performed in log-space (using `logsumexp`) to prevent numerical underflow, which is critical for long genomic sequences.
*   **Unsupervised Learning:** Uses the Baum-Welch algorithm (Expectation-Maximization) to learn transition and emission probabilities from the data without labeling.
*   **Performance Metrics:** Automatically calculates Accuracy, Sensitivity, and Specificity against ground truth annotations.

## 📂 Project Structure

To run this code successfully, ensure your directory looks like this:

```text
.
├── data/
│   ├── chr21.fa.gz           # Compressed FASTA sequence for Chromosome 21
│   └── cpgIslandExt.txt.gz   # CpG Island annotations (Ground Truth)
├── results/                  # Generated automatically
├── main.py                   # The HMM implementation script
├── requirements.txt
└── README.md