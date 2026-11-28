"""Statiska funktioner som återavvänds i hälsostudien"""

import numpy as np
from scipy import stats

def normal_ci(data, alpha=0.05):
    """Beräknar konfidensintervall för medelvärdet med t_fördelning"""
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 2:
        raise ValueError("alpha måste ligga mellan 0 och 1.")
    if not 0 < alpha < 1:
        raise ValueError("alpha måste ligger mellan 0 ch 1.")
    medel = data.mean()
    se = stats.sem(data)
    kritiskt_varde = stats.t.ppf(1 - alpha / 2, df=len(data) - 1)
    return float(medel - kritiskt_varde * se), float(medel + kritiskt_varde * se)

def bootstrap_ci(data, n_boot=10000, alpha=0.05, seed=42):
    """Beräknar percentil-bootstrapintervall för ett medelvärde."""
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 2 or n_boot < 1:
        raise ValueError("krävs minst två värden och n_boot minst 1.")
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(data), size=(n_boot, len(data)))
    bootstrap_medel = data[index].mean(axis=1)
    lo, hi = np.quantile(bootstrap_medel, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)

def bootstrap_diff_ci(a, b, n_boot=10000, alpha=0.05, seed=42):
    """Beräkna bootstrapintervall för skillnaden mellan två medelvärden"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("varje grupp måste innehålla minst två giltiga värden.")
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    skillnader = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.quantile(skillnader, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)

def permutation_test(a, b, n_perm=10000, seed=42):
    """Ensidigt permutationstest för H1: medel(a) är större än medel(b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Varje grupp måste innehålla minst två värden.")
    obs_diff = a.mean() - b.mean()
    alla = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    perm_diffar = np.empty(n_perm)
    for i in range(n_perm):
        blandat = rng.permutation(alla)
        perm_diffar[i] = blandat[:len(a)].mean() - blandat[len(a):].mean()
    p_varde = (np.sum(perm_diffar >= obs_diff) + 1) / (n_perm + 1)
    return float(obs_diff), float(p_varde), perm_diffar

def simulate_power(n1, n2, mean_diff, sd, n_sim=2000, alpha=0.05, seed=42):
    """Simulerar power för ett ensidigt Welch-test med gemensamt SDantagande"""
    if min(n1, n2) < 2 or sd <= 0 or n_sim < 1:
        raise ValueError("Kontrollera gruppstorlekar, sd och n_sim.")
    rng = np.random.default_rng(seed) 
    grupp1 = rng.normal(mean_diff, sd, size=(n_sim, n1))
    grupp2 = rng.normal(0, sd, size=(n_sim, n2))
    resultat = stats.ttest_ind(grupp1, grupp2, axis=1, equal_var=False, alternative="greater")
    return float(np.mean(resultat.pvalue < alpha))

def cramers_v(chi2, n, k):
    """Beräknar Cremer's V för att beskriva effektstorleken."""
    if n <= 0 or k <= 0:
        return float("nan")
    return float(np.sqrt(chi2 / (n * k)))






  