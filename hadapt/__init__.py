"""HADAPT: Hash-based Anomaly Detection of Advanced Persistent Threats in
streams of heterogeneous graphs.

W. Megherbi, A. E. Kiouche, M. Haddad, H. Seba. "Detection of advanced
persistent threats using hashing and graph-based learning on streaming data".
Applied Intelligence 54 (2024) 5879-5890.
https://doi.org/10.1007/s10489-024-05475-1

Each graph of the stream is turned into a string (one token per edge:
structural/temporal code + source, destination and edge types), cut into
substrings of length k that are hashed into an M-dimensional histogram. An
Isolation Forest trained on benign graphs scores the histograms in real time.
"""

__version__ = "2.0.0"
