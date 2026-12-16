"""Coalescent demographic simulations and phasing-error injection using msprime/tskit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import msprime
import numpy as np
import tskit


@dataclass
class SimulatedCohort:
    """Container for simulated phased diploid genomes and ground-truth spatial metadata."""

    ts: tskit.TreeSequence
    haplotypes: np.ndarray  # shape (N, 2, M), uint8 in {0, 1}
    dosages: np.ndarray  # shape (N, M), uint8 in {0, 1, 2}
    positions: np.ndarray  # shape (M,), float64 bp
    mafs: np.ndarray  # shape (M,), float64
    coords: np.ndarray  # shape (N, 2), float64 spatial coordinates
    deme_ids: np.ndarray  # shape (N,), int64
    coarse_ids: np.ndarray | None = None  # optional macro-clade labels (e.g. continent/region)


def _extract_cohort_from_ts(
    ts: tskit.TreeSequence,
    coords: np.ndarray,
    deme_ids: np.ndarray,
    coarse_ids: np.ndarray | None = None,
) -> SimulatedCohort:
    """Extract biallelic phased haplotypes, dosages, and MAFs from a tskit TreeSequence."""
    n_ind = ts.num_individuals
    G_raw = ts.genotype_matrix()  # shape (M_all, 2*N)
    biallelic_mask = G_raw.max(axis=1) == 1
    G_bi = G_raw[biallelic_mask].astype(np.uint8)
    positions = np.array([s.position for s in ts.sites()], dtype=np.float64)[biallelic_mask]

    H = G_bi.T.reshape(n_ind, 2, -1)
    dosages = H[:, 0, :] + H[:, 1, :]
    af = dosages.mean(axis=0) / 2.0
    mafs = np.minimum(af, 1.0 - af)

    poly = mafs > 0
    return SimulatedCohort(
        ts=ts,
        haplotypes=H[:, :, poly],
        dosages=dosages[:, poly],
        positions=positions[poly],
        mafs=mafs[poly],
        coords=coords,
        deme_ids=deme_ids,
        coarse_ids=coarse_ids,
    )


def simulate_stepping_stone_grid(
    grid_size: int = 4,
    n_per_deme: int = 30,
    seq_length: float = 20e6,
    recombination_rate: float = 1e-8,
    mutation_rate: float = 1.5e-8,
    deme_ne: float = 1000.0,
    ancestral_ne: float = 10000.0,
    migration_rate: float = 0.01,
    split_time: float = 100.0,
    seed: int = 42,
) -> SimulatedCohort:
    """Simulate a recent 2D stepping-stone grid splitting from an ancestral panmictic population.

    Inspired by Zaidi & Mathieson (2020): recent geographic structure (small split_time)
    creates subtle allele frequency drift among common SNPs but strong local haplotype/IBD
    sharing across nearby demes.
    """
    n_demes = grid_size * grid_size
    demography = msprime.Demography()

    deme_names = []
    for r in range(grid_size):
        for c in range(grid_size):
            name = f"d_{r}_{c}"
            deme_names.append(name)
            demography.add_population(name=name, initial_size=deme_ne)

    demography.add_population(name="ancestral", initial_size=ancestral_ne)

    # Nearest-neighbor symmetric migration on the 2D grid
    for r in range(grid_size):
        for c in range(grid_size):
            src = f"d_{r}_{c}"
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    dst = f"d_{nr}_{nc}"
                    demography.set_migration_rate(src, dst, migration_rate)

    # All grid demes merge into panmictic ancestral population at split_time
    demography.add_population_split(
        time=split_time, derived=deme_names, ancestral="ancestral"
    )
    demography.sort_events()

    samples = {name: n_per_deme for name in deme_names}

    ts = msprime.sim_ancestry(
        samples=samples,
        demography=demography,
        sequence_length=seq_length,
        recombination_rate=recombination_rate,
        ploidy=2,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=mutation_rate, random_seed=seed + 1)

    # Extract biallelic SNP matrix
    n_ind = ts.num_individuals
    coords = np.zeros((n_ind, 2), dtype=np.float64)
    deme_ids = np.zeros(n_ind, dtype=np.int64)
    for idx, ind in enumerate(ts.individuals()):
        pop_id = ts.node(ind.nodes[0]).population
        deme_ids[idx] = pop_id
        r, c = divmod(pop_id, grid_size)
        coords[idx] = [float(r), float(c)]

    return _extract_cohort_from_ts(ts, coords, deme_ids)


def simulate_discrete_islands(
    n_islands: int = 6,
    n_per_island: int = 60,
    seq_length: float = 20e6,
    recombination_rate: float = 1e-8,
    mutation_rate: float = 1.5e-8,
    island_ne: float = 1200.0,
    ancestral_ne: float = 10000.0,
    migration_rate: float = 0.002,
    split_time: float = 150.0,
    seed: int = 42,
) -> SimulatedCohort:
    """Simulate a symmetric discrete island model splitting from an ancestral population."""
    demography = msprime.Demography()
    island_names = [f"isl_{i}" for i in range(n_islands)]
    for name in island_names:
        demography.add_population(name=name, initial_size=island_ne)
    demography.add_population(name="ancestral", initial_size=ancestral_ne)

    for i in range(n_islands):
        for j in range(n_islands):
            if i != j:
                demography.set_migration_rate(island_names[i], island_names[j], migration_rate)

    demography.add_population_split(time=split_time, derived=island_names, ancestral="ancestral")
    demography.sort_events()

    ts = msprime.sim_ancestry(
        samples={name: n_per_island for name in island_names},
        demography=demography,
        sequence_length=seq_length,
        recombination_rate=recombination_rate,
        ploidy=2,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=mutation_rate, random_seed=seed + 1)

    n_ind = ts.num_individuals
    coords = np.zeros((n_ind, 2), dtype=np.float64)
    deme_ids = np.zeros(n_ind, dtype=np.int64)
    angles = np.linspace(0.0, 2.0 * np.pi, n_islands, endpoint=False)
    for idx, ind in enumerate(ts.individuals()):
        pop_id = ts.node(ind.nodes[0]).population
        deme_ids[idx] = pop_id
        coords[idx] = [np.cos(angles[pop_id]), np.sin(angles[pop_id])]

    return _extract_cohort_from_ts(ts, coords, deme_ids)


def simulate_hierarchical_tree(
    n_per_deme: int = 50,
    seq_length: float = 20e6,
    recombination_rate: float = 1e-8,
    mutation_rate: float = 1.5e-8,
    t_recent: float = 80.0,
    t_mid: float = 350.0,
    t_ancient: float = 1500.0,
    seed: int = 42,
) -> SimulatedCohort:
    """Simulate a 3-level hierarchical split tree: 2 continents -> 4 regions -> 8 local demes.

    Tests multi-timescale structure where ancient splits (T=1500) drive common-SNP PCs
    while recent splits (T=80) drive local haplotype sharing.
    """
    demography = msprime.Demography()
    local_names = [f"L{i}" for i in range(8)]
    region_names = [f"R{i}" for i in range(4)]
    cont_names = ["C0", "C1"]

    for name in local_names:
        demography.add_population(name=name, initial_size=1000.0)
    for name in region_names:
        demography.add_population(name=name, initial_size=2500.0)
    for name in cont_names:
        demography.add_population(name=name, initial_size=5000.0)
    demography.add_population(name="ancestral", initial_size=10000.0)

    # Recent sister-deme migration (within same region)
    for r in range(4):
        a, b = f"L{2 * r}", f"L{2 * r + 1}"
        demography.set_migration_rate(a, b, 0.008)
        demography.set_migration_rate(b, a, 0.008)

    # Merge local -> region at t_recent
    for r in range(4):
        demography.add_population_split(
            time=t_recent, derived=[f"L{2 * r}", f"L{2 * r + 1}"], ancestral=f"R{r}"
        )

    # Weak migration between regions within same continent
    for c in range(2):
        r0, r1 = f"R{2 * c}", f"R{2 * c + 1}"
        demography.add_migration_rate_change(time=t_recent, rate=0.002, source=r0, dest=r1)
        demography.add_migration_rate_change(time=t_recent, rate=0.002, source=r1, dest=r0)

    # Merge region -> continent at t_mid
    for c in range(2):
        demography.add_population_split(
            time=t_mid, derived=[f"R{2 * c}", f"R{2 * c + 1}"], ancestral=f"C{c}"
        )

    # Merge continents -> ancestral at t_ancient
    demography.add_population_split(time=t_ancient, derived=cont_names, ancestral="ancestral")
    demography.sort_events()

    ts = msprime.sim_ancestry(
        samples={name: n_per_deme for name in local_names},
        demography=demography,
        sequence_length=seq_length,
        recombination_rate=recombination_rate,
        ploidy=2,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=mutation_rate, random_seed=seed + 1)

    n_ind = ts.num_individuals
    coords = np.zeros((n_ind, 2), dtype=np.float64)
    deme_ids = np.zeros(n_ind, dtype=np.int64)
    coarse_ids = np.zeros(n_ind, dtype=np.int64)
    # Place 8 leaves in 2D: x encodes fine-scale position along hierarchy, y encodes continent/region
    for idx, ind in enumerate(ts.individuals()):
        pop_id = ts.node(ind.nodes[0]).population  # 0..7
        deme_ids[idx] = pop_id
        cont = pop_id // 4
        reg = (pop_id // 2) % 2
        leaf = pop_id % 2
        coarse_ids[idx] = cont
        coords[idx] = [float(pop_id), float(cont * 2.0 + reg * 0.7 + leaf * 0.25)]

    return _extract_cohort_from_ts(ts, coords, deme_ids, coarse_ids=coarse_ids)


def simulate_recent_admixture(
    n_demes: int = 8,
    n_per_deme: int = 50,
    seq_length: float = 20e6,
    recombination_rate: float = 1e-8,
    mutation_rate: float = 1.5e-8,
    t_admix: float = 15.0,
    t_div: float = 1500.0,
    seed: int = 42,
) -> SimulatedCohort:
    """Simulate a recent admixture cline across 8 demes with local post-admixture drift.

    Ancestry proportion from Source A varies linearly from 0.10 to 0.90 across demes 0..7,
    with post-admixture local drift (Ne=800) and neighbor migration (m=0.01) for t_admix gen.
    """
    demography = msprime.Demography()
    admix_names = [f"A{i}" for i in range(n_demes)]
    for name in admix_names:
        demography.add_population(name=name, initial_size=800.0)
    demography.add_population(name="SrcA", initial_size=5000.0)
    demography.add_population(name="SrcB", initial_size=5000.0)
    demography.add_population(name="ancestral", initial_size=10000.0)

    # Post-admixture neighbor migration along 1D cline
    for i in range(n_demes - 1):
        demography.set_migration_rate(admix_names[i], admix_names[i + 1], 0.01)
        demography.set_migration_rate(admix_names[i + 1], admix_names[i], 0.01)

    props = np.linspace(0.10, 0.90, n_demes)
    for i, name in enumerate(admix_names):
        p_a = float(props[i])
        demography.add_admixture(
            time=t_admix,
            derived=name,
            ancestral=["SrcA", "SrcB"],
            proportions=[p_a, 1.0 - p_a],
        )

    demography.add_population_split(time=t_div, derived=["SrcA", "SrcB"], ancestral="ancestral")
    demography.sort_events()

    ts = msprime.sim_ancestry(
        samples={name: n_per_deme for name in admix_names},
        demography=demography,
        sequence_length=seq_length,
        recombination_rate=recombination_rate,
        ploidy=2,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=mutation_rate, random_seed=seed + 1)

    n_ind = ts.num_individuals
    coords = np.zeros((n_ind, 2), dtype=np.float64)
    deme_ids = np.zeros(n_ind, dtype=np.int64)
    for idx, ind in enumerate(ts.individuals()):
        pop_id = ts.node(ind.nodes[0]).population
        deme_ids[idx] = pop_id
        # 2D coordinate: (ancestry cline position, subtle orthogonal local position)
        coords[idx] = [float(pop_id), float(np.sin(np.pi * pop_id / (n_demes - 1)))]

    return _extract_cohort_from_ts(ts, coords, deme_ids)


def inject_switch_errors(
    haplotypes: np.ndarray, switch_rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Inject realistic Markov phasing switch errors at heterozygous sites.

    Preserves exact unphased diploid genotypes (h0 + h1 is invariant), while flipping
    phase parity with probability `switch_rate` at each heterozygous marker.
    """
    if switch_rate <= 0.0:
        return haplotypes.copy()

    H_err = haplotypes.copy()
    n_ind, _, n_snps = H_err.shape
    for i in range(n_ind):
        het_idx = np.flatnonzero(H_err[i, 0] != H_err[i, 1])
        if het_idx.size <= 1:
            continue
        switches = rng.random(het_idx.size) < switch_rate
        # Cumulative XOR parity along heterozygous sites
        flip_mask = np.cumsum(switches) % 2 == 1
        flip_sites = het_idx[flip_mask]
        if flip_sites.size > 0:
            tmp = H_err[i, 0, flip_sites].copy()
            H_err[i, 0, flip_sites] = H_err[i, 1, flip_sites]
            H_err[i, 1, flip_sites] = tmp
    return H_err


def compute_true_tree_sequence_pcs(
    ts: tskit.TreeSequence, n_components: int = 15, max_time: float | None = None
) -> np.ndarray:
    """Compute exact top PCs of the true genealogical branch-length eGRM from tskit.

    When `max_time` is provided, truncates the tree sequence via `ts.decapitate(max_time)`
    so only genealogical branches younger than `max_time` generations contribute (a true
    time-stratified ARG oracle!).
    """
    from scipy.sparse.linalg import LinearOperator, eigsh

    ts_use = ts.decapitate(float(max_time)) if max_time is not None else ts
    n_ind = ts_use.num_individuals
    n_nodes = ts_use.num_samples

    ind_nodes = np.array([ind.nodes for ind in ts_use.individuals()], dtype=np.int64)

    def matvec(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        vc = v - v.mean()
        w_node = np.zeros((n_nodes, 1), dtype=np.float64)
        w_node[ind_nodes[:, 0], 0] = 0.5 * vc
        w_node[ind_nodes[:, 1], 0] = 0.5 * vc
        out_node = ts_use.genetic_relatedness_vector(
            w_node, mode="branch", centre=True, span_normalise=True
        )[:, 0]
        out_ind = 0.5 * (out_node[ind_nodes[:, 0]] + out_node[ind_nodes[:, 1]])
        return out_ind - out_ind.mean()

    op = LinearOperator((n_ind, n_ind), matvec=matvec, dtype=np.float64)
    eigvals, eigvecs = eigsh(op, k=n_components, which="LA", tol=1e-5)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    return eigvecs * np.sqrt(eigvals)[None, :]


def compute_true_tree_sequence_gram(
    ts: tskit.TreeSequence, max_time: float | None = None
) -> np.ndarray:
    """Compute the exact full N x N centered branch-length eGRM (optionally time-truncated).

    Uses a single batched C call to `genetic_relatedness_vector` with diploid weights.
    """
    ts_use = ts.decapitate(float(max_time)) if max_time is not None else ts
    n_ind = ts_use.num_individuals
    n_nodes = ts_use.num_samples
    ind_nodes = np.array([ind.nodes for ind in ts_use.individuals()], dtype=np.int64)

    # W_node has shape (2N, N): column j puts 0.5 weight on individual j's two haplotypes
    W_node = np.zeros((n_nodes, n_ind), dtype=np.float64)
    arange_n = np.arange(n_ind)
    W_node[ind_nodes[:, 0], arange_n] = 0.5
    W_node[ind_nodes[:, 1], arange_n] = 0.5

    out_node = ts_use.genetic_relatedness_vector(
        W_node, mode="branch", centre=True, span_normalise=True
    )  # shape (2N, N)
    K = 0.5 * (out_node[ind_nodes[:, 0], :] + out_node[ind_nodes[:, 1], :])
    K = 0.5 * (K + K.T)
    # Double-center in individual space
    K = K - K.mean(axis=1, keepdims=True) - K.mean(axis=0, keepdims=True) + K.mean()
    return K
