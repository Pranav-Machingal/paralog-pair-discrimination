# Iterative Graph-Partitioning Train/Test Split

```pseudocode
function find_split(LCSS_MATRIX, N, CUTOFF):
    // 1. Build a Graph where edges exist if similarity exceeds the cutoff
    Initialize empty Graph G with N nodes
    For each pair of sequences (i, j):
        If LCSS_MATRIX(i, j) > CUTOFF:
            Add edge between node i and node j in G

    // 2. Find Isolated Clusters (Connected Components)
    COMPONENTS = FindConnectedComponents(G)
    
    // 3. Define the exact target size for a 20% Test Set
    TARGET_SIZE = integer(0.20 * N)
    If TARGET_SIZE == 0 and N > 1:
        TARGET_SIZE = 1
        
    // 4. Use Dynamic Programming (Subset Sum) to find a combination of clusters
    // DP_TABLE maps a `total_size` to a `list_of_components` that achieve that size
    DP_TABLE = { 0: [] }
    
    For each COMPONENT in COMPONENTS:
        SIZE = length(COMPONENT)
        NEW_ENTRIES = empty dictionary
        
        For each (CURRENT_SIZE, CURRENT_LIST) in DP_TABLE:
            If CURRENT_SIZE + SIZE <= N:
                If (CURRENT_SIZE + SIZE) is not in DP_TABLE:
                    NEW_ENTRIES[CURRENT_SIZE + SIZE] = CURRENT_LIST + [COMPONENT]
                    
        Add NEW_ENTRIES to DP_TABLE

    // 5. Find the combination that is closest to our TARGET_SIZE
    BEST_SIZE = -1
    MIN_DIFFERENCE = infinity
    
    For each SIZE in DP_TABLE:
        // Ignore combinations that are entirely empty or take the entire dataset
        If SIZE == 0 or SIZE == N:
            continue
            
        DIFFERENCE = absolute_value(SIZE - TARGET_SIZE)
        If DIFFERENCE < MIN_DIFFERENCE:
            MIN_DIFFERENCE = DIFFERENCE
            BEST_SIZE = SIZE

    // 6. Enforce a strict tolerance bound (± 5% of N)
    TOLERANCE = maximum(1, 0.05 * N)
    
    If BEST_SIZE != -1 AND absolute_value(BEST_SIZE - TARGET_SIZE) <= TOLERANCE:
        // A valid subset of isolated clusters was found!
        TEST_INDICES = flatten(DP_TABLE[BEST_SIZE])
        Return TEST_INDICES
    Else:
        // Impossible to isolate 20% without breaking edges
        Return NULL


function create_dataset_split(SEQUENCES):
    N = length(SEQUENCES)
    LCSS_MATRIX = ComputeAllPairwiseLCSS(SEQUENCES)
    
    CUTOFF = 0.60
    TEST_INDICES = NULL
    
    // Loop and increase stringency if the graph is too highly connected
    While CUTOFF <= 1.00:
        TEST_INDICES = find_split(LCSS_MATRIX, N, CUTOFF)
        
        If TEST_INDICES is not NULL:
            Break loop
            
        // If a split isn't possible, fragment the super-clusters by raising the cutoff
        CUTOFF = CUTOFF + 0.01

    If TEST_INDICES is NULL:
        // Fallback for edge-cases (e.g., all 100% identical sequences)
        TEST_INDICES = first 20% of indices
        CUTOFF = 1.00
        
    TRAIN_INDICES = All indices NOT IN TEST_INDICES
    
    Save TRAIN_INDICES as Train_Dataset
    Save TEST_INDICES as Test_Dataset
    Save CUTOFF to dataset_info.csv
```
