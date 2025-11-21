import random
import math
from collections import Counter
import networkx as nx
import matplotlib.pyplot as plt

import numpy as np
import scipy as sc
import scipy.sparse as sp

from matgen.base import CellComplex
from matgen.entropic import TripleJunctionSet
from matgen import matutils
import concurrent.futures
import scipy.sparse.linalg as spla

    
def fitness_function(name, vector1):      
   
    # Load and copy the sparse matrix
    A2 = np.loadtxt(r"C:\Users\belda\OneDrive\Documents\Year 3\Individual Project\Voronoi_300cells\A2 (1).txt")
    #A2 = np.loadtxt(r"C:\Users\belda\OneDrive\Documents\Year 3\Individual Project\Voronoi_10cells\sparse10volume\A2.txt")
    #A1 = np.loadtxt(r"C:\Users\belda\OneDrive\Documents\Year 3\Individual Project\Voronoi_300cells\A1 (1).txt")
    #A2 = A1

    A2_copy = A2.copy()   
       # Identify inactive faces (where vector[i] == 0)
    inactive_faces = set(np.where(np.array(vector1) == 0)[0])
       # Create mask to keep rows where neither face is inactive
    mask = ~np.isin(A2_copy[:, 0], list(inactive_faces)) & ~np.isin(A2_copy[:, 1], list(inactive_faces))    
       # Apply mask to remove rows with inactive faces
    A2_copy = A2_copy[mask]
       # Calculate the number of connected components
    
    c = 0     
    index_map = np.empty((0,2))
    for x in np.unique(A2_copy[:,1]):
        index_map = np.vstack((index_map, np.array([[x, c]])))
        c += 1
    index_map = index_map.astype(int)
    # Store A2_copy for safety
    reduced_A = np.copy(A2_copy)

    # Use the index map to reassign faces from 0 to N (N = Number of faces)
    for i in range(A2_copy.shape[0]):
        reduced_A[i,0] = index_map[index_map[:,0]==reduced_A[i,0]][0,1]
        reduced_A[i,1] = index_map[index_map[:,0]==reduced_A[i,1]][0,1]
 
    reduced_graph = sc.sparse.csr_matrix((reduced_A.astype(int)[:,2], (reduced_A.astype(int)[:,0], reduced_A.astype(int)[:,1]))).astype(float)
    G = nx.convert_matrix.from_scipy_sparse_array(reduced_graph)
    components = list(nx.connected_components(G))
    component_sizes = [len(c) for c in components]
    n_components = len(components)


    # Get the index for the universal point 
    univ = np.max(reduced_A) + 1
    
    # Loop through all faces and connect them to the universal point
    for j in np.unique(reduced_A[:, 0]):
       reduced_A = np.vstack((reduced_A, np.array([[j, univ, 1]])))
    
    
    univ = int(np.max(reduced_A))
    choices = [0.5e-7, 1e-7, 1.5e-7]
    vector2 = [random.choice(choices) for _ in range(univ+1)]
    vector2[-1] = 1e9

    #Shannon entropy of types of inclusions
    inclusion_vector = vector2[:-1] # remove the ceramic resistance
    counts = Counter(inclusion_vector)
    proportions = {key: counts[key] / len(inclusion_vector) for key in counts}
    #Shannon entropy calc
    shannon_entropy = sum(p * math.log(p) for p in proportions.values())
    
    D = []
    for cell in range(univ+1):
        adjacents = reduced_A[reduced_A[:,1] == cell][:,0].tolist() # gives the indices of the 2-cells that are adjacent to 'cell'
        R = []
        for j in adjacents:
            R.append(vector2[int(j)]) # 'vector2' codifies the resistances of each 2-cell
        D.append(sum(R))
        if cell != univ:
            D[-1] += vector2[-1]
    
    # Adding the univ row in the Adjacency matrix
    n_columns = max(reduced_A.astype(int)[:,1])
    for x in range (n_columns):
        reduced_A = np.vstack((reduced_A.astype(int), np.array([[n_columns, x, 1]]))) # Connecting every point to univ
    #reduced_graph = sc.sparse.csr_matrix((reduced_A[:,2], (reduced_A[:,0], reduced_A[:,1]))).astype(float) # Storing in plotable format
  
   # Weighting the Adjacency matrixes off diagonal components
    reduced_A = reduced_A.astype(float)
    for a, (i, j, _) in enumerate(reduced_A):
       if i == univ or j == univ:
           reduced_A[a, 2] = vector2[-1]  # Resistance for universal point
       else:
           reduced_A[a, 2] = vector2[int(i)] + vector2[int(j)] # Resistance modelled as A+B where A,B are the resistances of connected nodes
                      
    L = np.copy(reduced_A)
    L[:,2] *= -1    

    for x in range(len(D)):
        L = np.vstack((L, np.array([[x, x, D[x]]])))
    
    L = sc.sparse.csr_matrix((L[:,2], (L[:,0].astype(int), L[:,1].astype(int)))).astype(float)
    
    n=L.shape[0]
    k1 = int(n/2)
    k2 = n-k1
    
    eig = sorted(sc.sparse.linalg.eigsh(L, k=k1, return_eigenvectors = False, which = 'LM').tolist() +
                  sc.sparse.linalg.eigsh(L, k=k2, return_eigenvectors = False, which = 'SM').tolist())
    
    
    
    #eig, success = compute_eigenvalues(L)
    
    res = len(eig) * sum([1/x for x in eig])
    fitness = 1/res

    return name, fitness, reduced_graph, shannon_entropy, n_components, component_sizes


def parallel_compute_fitness(parents):

    fitness_scores = {}
    graph_library = []
    shannon_library = []
    n_components_library = []
    components_library = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=100) as executor:
        futures = {executor.submit(fitness_function, name, vector1): name for name, vector1 in parents.items()}
        
        # Retrieve results as they complete
        for future in concurrent.futures.as_completed(futures):
            name, fitness, graph, shannon_entropy, n_components, components = future.result()
            fitness_scores[name] = fitness
            graph_library.append((graph, fitness))
            shannon_library.append(( shannon_entropy, fitness))
            n_components_library.append((n_components, fitness))
            components_library.append((components, fitness))
            

    # Sort results by fitness (descending order)
    sorted_fitness = sorted(fitness_scores.items(), key=lambda x: x[1], reverse=True)
    sorted_graph = sorted(graph_library, key=lambda x: x[1], reverse=True)
    sorted_shannon = sorted(shannon_library, key=lambda x: x[1], reverse=True)
    sorted_n_compnents = sorted(n_components_library, key=lambda x: x[1], reverse=True)
    sorted_compnents = sorted(components_library, key=lambda x: x[1], reverse=True)
    # Get the fittest graph
    fittest_graph = sorted_graph[0][0] if sorted_graph else None
    fittest_shannon =  sorted_shannon[0][0] if sorted_graph else None
    fittest_n_components =  sorted_n_compnents[0][0] if sorted_graph else None
    fittest_components =  sorted_compnents[0][0] if sorted_graph else None

    return sorted_fitness, fittest_graph, fittest_shannon, fittest_n_components, fittest_components




    