# Quantum-recovery-certification

Deterministic Python verification suite, benchmark data, and vector figures accompanying:

> **Certifying coherent quantum recovery beyond radiation spectra**  
> Amritash Patra (ORCID: 0009-0003-5244-9387)

## Reproducing all results and figures

```bash
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python3 recover.py | tee results.txt
sha256sum -c SHA256SUMS
