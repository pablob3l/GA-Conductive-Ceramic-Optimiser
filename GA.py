import random
import math
from collections import Counter
import numpy as np
import scipy as sc
import scipy.sparse as sp
import mat_model
from matgen.base import CellComplex
from matgen.entropic import TripleJunctionSet
from matgen import matutils

def compute_shannon(parents):
    """
    Compute the Shannon entropy for each vector.
    Higher entropy indicates a more even distribution and thus higher fitness.
    """
    fitness_scores = {}
    for name, vector in parents.items():
        vector_length = len(vector)
        counts = Counter(vector)
        proportions = {key: counts[key] / vector_length for key in counts}
        # Shannon entropy
        fitness = sum(p * math.log(p) for p in proportions.values())
        fitness_scores[name] = fitness
    # Since we are maximizing fitness, sort in descending order (highest fitness first)
    sorted_fitness = sorted(fitness_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_fitness


def getvalues(pop_size=20, vector_length=2071, mutation_rate=0.05, mode="Uniform", selection_method="top-k"):
    """
    Set initial inputs.
    """
    pop_size = pop_size   # Population size
    filename = r"C:\Users\belda\OneDrive\Documents\Year 3\Individual Project\Voronoi_10cells\n10-id1.tess"
    cell_complex = CellComplex.from_tess_file(filename, with_cell_size=True)
    vector_length = vector_length # Number of genes in each vector 10Ncell: 61 300Ncell:2071/3544 1000Ncell: 7231 
    possible_values = [1,0]
    mutation_rate = mutation_rate  # % chance of mutation per gene
    mode = mode #["Uniform", "Single-point"]
    selection_method = selection_method
    return pop_size, vector_length, possible_values, mutation_rate, mode, selection_method

def generate_vectors(pop_size, vector_length, possible_values):
    """
    Generate a dictionary of random vectors.
    """

    vectors = {}
    for i in range(1, pop_size + 1):
        vector_name = f"V_{i}"
        vector = [random.choice(possible_values) for _ in range(vector_length)]
        vectors[vector_name] = vector
    return vectors

# def generate_vectors(pop_size, vector_length, possible_values):
#     vectors = {}
    
#     inclusion_fraction = random.uniform(1, 1)
#     inclusions = int(vector_length * inclusion_fraction)  # Number of inclusions(1s) needed
    
#     for i in range(1, pop_size + 1):
#         vector_name = f"V_{i}"
        
#         # Start with all zeros
#         vector = [0] *vector_length
        
#         # Randomly assign positions of inclusions
#         inclusion_indices = random.sample(range(vector_length), inclusions)
        
#         # Set positions to 1
#         for index in inclusion_indices:
#             vector[index] = 1
        
#         vectors[vector_name] = vector

#     return vectors

def uniform_crossover(parent1, parent2):
    """
    Perform uniform crossover between two parent vectors.
    """
    return [random.choice([gene1, gene2]) for gene1, gene2 in zip(parent1, parent2)]

def single_point_crossover(parent1, parent2):
    """
    Perform single-point crossover by choosing a random crossover point.
    """
    point = random.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

def roulette_wheel_selection(sorted_fitness, parents, num_selected):

    fitness_values = sorted_fitness

    # Compute roulette wheel size
    total = sum(f for _, f in fitness_values)

    selected = {}
    while len(selected) < num_selected:
        r = random.uniform(0, total)
        accumulator = 0.0
        for name, fitness in fitness_values:
            accumulator += fitness
            if accumulator >= r:
                selected[name] = parents[name]
                break

    return selected


def recombine_and_mutate(parents, vector_length, possible_values, mutation_rate, mode, selection_method,):
    """
    Compute fitness, select the parents,
    and recombine & mutate to produce a new generation.
    """
    num_parents = len(parents)
    sorted_fitness, fittest_graph, shannon_entropy, n_components, components  = mat_model.parallel_compute_fitness(parents)
    
    # Retrieve the best candidate (elite) for elitism.
    elite_name, elite_fit = sorted_fitness[0]
    elite_candidate = parents[elite_name]
    
    Apoptosis=False
    if Apoptosis:
        threshold = 0.1 * elite_fit
        underperformers = [name for name, fit in sorted_fitness if fit < threshold]

        # Remove underperforming vectors
        for name in underperformers:
                del parents[name]

       
        for i in range(1, len(underperformers) + 1):
            new_name = f"VN_{i}"
            new_vector = [random.choice(possible_values) for _ in range(vector_length)]
            parents[new_name] = new_vector
        sorted_fitness, fittest_graph, shannon_entropy, n_components, components  = mat_model.parallel_compute_fitness(parents)
        num_parents = len(parents)
            
    
    # Number of parents 20% of population. Ensure at least 2 parents for crossover.
    num_selected = max(2, int(num_parents * 0.2))
    if selection_method == "roulette":
        selected_parents = roulette_wheel_selection(sorted_fitness, parents, num_selected) #Roulette wheel selection
    else:  # Make the default select top-20%
        selected_parents = {name: parents[name] for name, _ in sorted_fitness[:num_selected]}
   
    selected_names = list(selected_parents.keys())
    new_generation = {}
    child_count = 0

    # Generate children until we have enough to maintain the population size.
    # Reserve one slot for the elite candidate.
    while child_count < num_parents - 1:
        # Randomly select two parents from the top group.
        parent1 = selected_parents[random.choice(selected_names)]
        parent2 = selected_parents[random.choice(selected_names)]

        # Apply the chosen crossover method.
        if mode == "Uniform":
            child1 = uniform_crossover(parent1, parent2)
            child2 = uniform_crossover(parent1, parent2)
        elif mode == "Single-point":
            child1, child2 = single_point_crossover(parent1, parent2)

        # Apply mutation: each gene has a chance to mutate.
        child1 = [random.choice(possible_values) if random.random() < mutation_rate else gene for gene in child1]
        child2 = [random.choice(possible_values) if random.random() < mutation_rate else gene for gene in child2]

        new_generation[f"C_{child_count+1}"] = child1
        child_count += 1

        if child_count < num_parents - 1:
            new_generation[f"C_{child_count+1}"] = child2
            child_count += 1

    # Add the elite candidate to ensure its survival.
    new_generation["Elite"] = elite_candidate

    return new_generation, sorted_fitness, fittest_graph, shannon_entropy, n_components, components


def run_evolution(generations=10):
    """
    Run the genetic algorithm for a set number of generations.
    """
    pop_size, vector_length, possible_values, mutation_rate, mode = getvalues()
    
    # Step 1: Generate the initial population.
    parent_vectors = generate_vectors(pop_size, vector_length, possible_values)
    
    print("Initial Parent Vectors:")
    for name, vector in parent_vectors.items():
        print(f"{name}: {vector}".replace("'","" ))
    print("\n")
    
    # Evolve over the specified number of generations.
    for gen in range(1, generations + 1):
        print(f"--- Generation {gen} ---")
        
        # Compute and display fitness for the current population.
        fitness, _, _, _= mat_model.parallel_compute_fitness(parent_vectors)
        for name, fit in fitness:
            print(f"{name}: Fitness = {fit:.3f}")
        print("\n")
        
        # Recombine and mutate to create the next generation.
        parent_vectors = recombine_and_mutate(parent_vectors, vector_length, possible_values, mutation_rate, mode)
        
        print("New Generation Vectors:")
        for name, vector in parent_vectors.items():
            print(f"{name}: {vector}".replace("'","" ))
        print("\n")
    
    # Final fitness summary.
    print("Final Population Fitness:")
    final_fitness, _ , _, _= mat_model.parallel_compute_fitness(parent_vectors)
    for name, fit in final_fitness:
        print(f"{name}: Fitness = {fit:.3f}")

