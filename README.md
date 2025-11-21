# Optimising rGO/Ceramic Composite Conductivity Using a Genetic Algorithm

This project implements a **genetic algorithm (GA)** and a **graph-based material model** to optimise the spatial distribution of reduced graphene oxide (rGO) inclusions inside a ceramic microstructure. The aim is to **maximise electrical conductivity** while keeping filler content low, offering a computational alternative to expensive experimental trials.

The ceramic microstructure is generated using a **Voronoi tessellation**, and each grain boundary is treated as a possible site for a graphene inclusion. Candidate solutions are represented as **binary state vectors**, where each bit indicates whether a boundary contains ceramic (`0`) or graphene (`1`). Conductivity is evaluated using a **spectral graph theory approach**, where a weighted Laplacian is constructed and eigenvalues are used to compute the effective network resistance.

The GA evolves these inclusion patterns over multiple generations using:

- **Selection** (top-k or roulette wheel)
- **Crossover** (uniform or single-point)
- **Mutation**
- **Elitism**
- Optional **apoptosis** (removal of weak solutions)

This workflow produces increasingly conductive inclusion networks and reveals structural patterns associated with optimal conductivity.

---

## How to Run the Code (Simple Version)

1. **Install Python 3.9+**

2. **Install dependencies:**
   ```bash
   pip install numpy scipy networkx matplotlib
   ```

3. **Place your input files**  
   - `A2.txt` (adjacency matrix)  
   - `.tess` microstructure file  

   into a folder called `data/`

4. **Edit file paths**  
   In `mat_model.py` and `GA.py`, replace the hard-coded Windows paths with:

   ```python
   "data/A2.txt"
   "data/yourfile.tess"
   ```

5. **Run the Genetic Algorithm**
   ```bash
   python GA.py
   ```

---

## Project Structure

```
GA.py           # Genetic algorithm & evolution loop
mat_model.py    # Material model & conductivity fitness function
data/           # Adjacency matrix + tessellation files (user provided)
```

---

## What the Code Achieves

- Models a ceramic/rGO composite using cell-complex and graph representations  
- Computes effective conductivity via Laplacian eigenvalues  
- Finds inclusion patterns that minimise resistance / maximise conductivity  
- Allows exploration of platelet-like vs fibre-like inclusion behaviour  
- Provides insights into network topology at high conductivity  

---

## Background and Theory (Very Short)

Conductivity in ceramic–graphene systems emerges when the rGO network surpasses the **percolation threshold**. Instead of adding more filler (which weakens the ceramic), this project **optimises the spatial arrangement** of inclusions.

Conductivity is evaluated using **spectral graph methods**.  
Eigenvalues of the Laplacian encode connectivity and path redundancy.  
The GA maximises conductivity by evolving inclusion patterns that produce favourable eigenvalue distributions.

---

## Credits

This project is based on the dissertation:

**“A Genetic Approach to Designing a Highly Conductive Composite with Graphene Inclusion”**  
_P. Belda Bertran, University of Manchester (2025)_  
Supervisor: **Dr. Elijah Borodin**

All code in `GA.py` and `mat_model.py` was written for this project.
