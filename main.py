import numpy as np
import math
import matplotlib.pyplot as plt
import os

os.makedirs("plots", exist_ok=True)  # make sure the output folder exists
plt.rcParams["figure.figsize"] = (16, 9) 
plt.rcParams["axes.grid"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 14

# -----------------------------
# 1. Link class
# -----------------------------
class Link:
    """
    Represents a single microscopic element that can point +1 or -1.
    """
    def __init__(self, a=1.0, f=0.0, kBT=1.0):
        self.a = a
        self.f = f
        self.kBT = kBT
        self._update_probabilities()

    def _update_probabilities(self):
        beta = 1.0 / self.kBT
        self.p_plus = 0.5 * (1.0 + np.tanh(beta * self.f * self.a))
        self.p_minus = 1.0 - self.p_plus

    def set_force(self, f):
        """Allow RubberBand to update the force and recompute p_plus quickly."""
        self.f = f
        self._update_probabilities()

    def set_kBT(self, kBT):
        """Allow RubberBand to update temperature and recompute p_plus."""
        self.kBT = kBT
        self._update_probabilities()

    def orientation(self, rng, size=None):
        """
        Sample +1/-1 orientations using the local probabilities p_plus/p_minus.
        """
        return rng.choice([-1, 1], size=size, p=[self.p_minus, self.p_plus])


# -----------------------------
# 2. RubberBand class
# -----------------------------
class RubberBand:
    """Represents a full chain of N links, vectorized for many samples."""

    def __init__(self, seed, N, a=1.0, biased=False, kBT=1.0, force=0.0):
        """
        Parameters
        ----------
        seed : int
            Random seed for reproducibility.
        N : int
            Number of links in the rubber band.
        a : float
            Length of each link.
        biased : bool
            If True, sample links using biased probabilities (Task III).
        kBT : float
            Thermal energy (k_B * T). Used for beta = 1 / kBT.
        force : float
            External pulling force f.
        """
        self.N = N
        self.a = a
        self.seed = seed
        self.rng = np.random.default_rng(seed)  # reproducible NumPy RNG
        self.biased = biased
        self.kBT = kBT
        self.force = force

        # If biased=False, we set f=0 for unbiased sampling
        f_for_link = force if biased else 0.0
        self.link = Link(a=a, f=f_for_link, kBT=kBT)

    # ----------------------------- Task I -----------------------------
    def sample_unbiased(self, M):
        """
        Generate M independent unbiased chains and compute their total lengths.
        Each link has equal probability of pointing +1 or -1.
        """
        # Generate plus/minus 1 for each of M chains × N links
        choices = np.array([-1, 1], dtype=int)  # create a 1D array containing -1 and +1, shape (2,)
        directions = self.rng.choice(choices, size=(M, self.N))  # randomly choose -1 or +1 for each link in each chain, shape (M, N)
        # in general, .choice() helps to randomly select elements from a given array

        # Sum along the link dimension (axis=1) to get the length per rubber band
        sum_per_band = np.sum(directions, axis=1)   # shape (M,)

        # Store lengths as class attribute
        self.lengths = self.a * sum_per_band    # shape (M,), lengths of each band (M rubber bands in total)
        self.M = M

        return self.lengths

    def analytic_P_L(self):
        """Return the exact analytic distribution P(L)."""
        n_values = np.arange(self.N + 1)    # possible number of +1 links: 0, 1, 2, ..., N
        P_theory = np.array([math.comb(self.N, n) / (2 ** self.N)
                             for n in n_values], dtype=float)
        # math.comb(self.N, n) computes the binomial coefficient "N choose n"
        L_values = self.a * (2 * n_values - self.N) # all possible lengths (0, 1, ..., N), shape (N+1,)
        return L_values, P_theory

    # ----------------------------- Task II -----------------------------
    def boltzmann_weights(self, f, beta=1.0):   # beta = 1/(kT) and we set k=1, T=1 for simplicity
        """
        Compute the Boltzmann weights for each microstate under force f.

        w_i = exp(beta * f * L_i)
        Assumes self.lengths exists (from sample_unbiased).
        """
        if not hasattr(self, "lengths"):
            raise RuntimeError("You must generate lengths first using sample_unbiased().")

        # Compute weights
        weights = np.exp(beta * f * self.lengths)  # shape (M,)

        """
        The Boltzmann weights: w_i = e^{β f L_i}
        When f and L_i are moderate, these exponentials stay small. 
        But when N = 100 and f = 0.1, the largest L_i ≈ 100 ⇒ β f L_i = 10 ⇒ e^{10} ≈ 22,000.
        If we used an even bigger f, some weights could be 10^{40} or more, which causes numerical overflow (infinity) 
        or makes small weights vanish to 0 (underflow).
        So dividing all weights by their mean value prevents this, by keeping them around order 1.
        Mathematically, this normalization does not change the relative weights, which is what matters for reweighting:
        In any reweighted quantity:
            <A>_f = (Σ w_i A_i) / (Σ w_i)
        if you multiply all w_i by a constant C,
            (Σ Cw_i A_i) / (Σ Cw_i) = (Σ w_i A_i) / (Σ w_i)
        The constant C = 1/⟨w⟩ cancels out.
        """
        weights /= np.mean(weights)

        return weights  # one weight per sampled chain, same length as self.lengths

    def analytic_Pf_L(self, f, beta=1.0):
        """
        Analytic biased distribution:
            P_f(L) = Ω(N,n) * exp(beta*f*L) / Z(f)
        returns (L_values, P_f_theory)
        """
        # base degeneracy Ω(N,n) via binomial
        n_values = np.arange(self.N + 1)
        """
        A bit about np.arange(stop): It creates an array of evenly spaced values starting from 0 up to 
        (but not including) the specified stop value. In this case, np.arange(self.N + 1) generates an 
        array of integers from 0 to N, inclusive.
        """
        L_values = self.a * (2 * n_values - self.N)  # all possible lengths, shape (N+1,)

        # unnormalized weights: Ω * exp(beta f L)
        """np.empty_like() is better than np.zeros_like() in this case?"""
        raw = np.empty_like(L_values, dtype=float)
        for idx, n in enumerate(n_values):
            L = L_values[idx]
            raw[idx] = math.comb(self.N, n) * math.exp(beta * f * L)

        # normalize
        Z = np.sum(raw)
        P_f_theory = raw / Z
        return L_values, P_f_theory

    def weighted_histogram(self, L_values, weights):
        """
        Build a discrete, weighted histogram over the allowed L-values.
        Returns P_f_MC aligned with L_values.
        """
        # map each discrete L to sum of weights at that L
        # first, make an empty accumulator
        P_weighted = np.zeros(len(L_values), dtype=float)

        # a dictionary that keys are L values and values are their indices in L_values; 
        # specifically: index = {-100: 0, -98: 1, ..., 100: 100}
        index = {L: i for i, L in enumerate(L_values)}

        # accumulate weights per observed sample
        for L, w in zip(self.lengths, weights):
            # reminder: zip() helps pair elements from two arrays together 
            # so that we can iterate over them in parallel
            # lengths are exactly on the discrete grid, so this lookup is exact
            i = index[L]
            P_weighted[i] += w

        """
        Each time you encounter a microstate with length L_i, you don't just add 1 to that bin (as in a normal histogram), 
        you add w_i.
        So now every bin contains the sum of weights of all microstates that had that length.
        However, this is not yet a probability distribution, because the sum of weights in all bins 
        does not necessarily equal 1. So we need to normalize it next.
        """

        # normalize to make it a probability distribution
        total_w = np.sum(weights)
        P_weighted /= total_w   # shape (N+1,)
        
        return P_weighted   # one probability per L value, shape (N+1,)

    # ----------------------------- Task III -----------------------------
    def sample_biased(self, M):
        """
        Generate M biased chains directly under external force self.force.
        Each link has probability p+ = 0.5*(1 + tanh(beta*f*a)) to point +1.
        """
        # Keep Link in sync with current RubberBand parameters
        self.link.set_force(self.force if self.biased else 0.0)
        self.link.set_kBT(self.kBT)

        # --- Draw directions using bias (vectorized; same speed as before) ---
        directions = self.link.orientation(self.rng, size=(M, self.N))

        # --- Compute total chain lengths ---
        lengths = self.a * np.sum(directions, axis=1)

        # --- Store for later analysis ---
        self.lengths = lengths
        self.M = M

        return self.lengths

    def analytic_mean_std(self, f):
        """
        Analytic mean <L> and standard deviation sigma_L for a biased chain
        under external force f.

        Returns
        -------
        mean_L : float
            Theoretical mean extension.
        std_L : float
            Theoretical standard deviation of L.
        """
        beta = 1.0 / self.kBT
        mean_L = self.N * self.a * np.tanh(beta * f * self.a)
        std_L = self.a * np.sqrt(self.N) / np.cosh(beta * f * self.a)
        return mean_L, std_L

# -----------------------------
# main(): runs Tasks I–II-III
# -----------------------------
if __name__ == "__main__":
    # ================================================================
    # PARAMETERS AND INITIALIZATION
    # ================================================================
    N = 100              # number of links in the chain
    a = 1.0              # link length
    M = 1_000_000        # number of Monte Carlo samples
    seed = 49            # fixed random seed for reproducibility
    kBT = 1.0            # thermal energy (k_B * T)
    beta = 1.0 / kBT     # inverse temperature
    small_forces = [0.01, 0.05, 0.10]
    large_forces = [0.5, 1.0]

    # Initialize the rubber band (unbiased)
    band = RubberBand(seed, N, a)

    # ================================================================
    # TASK I - UNBIASED DISTRIBUTION
    # ================================================================
    print("\n=== Task I: Unbiased Sampling ===")

    # 1. Monte Carlo sampling
    lengths = band.sample_unbiased(M)

    # 2. Compute theoretical distribution
    L_values, P_theory = band.analytic_P_L()

    # 3. Histogram counts
    edges = np.concatenate(([L_values[0] - a], L_values + a))
    O, _ = np.histogram(lengths, bins=edges)
    E = M * P_theory

    # 4. Chi² / ndf
    mask = E > 10
    chi2 = np.sum((O[mask] - E[mask]) ** 2 / E[mask])
    ndf = mask.sum() - 1
    chi2_ndf = chi2 / ndf
    print(f"Chi2/ndf = {chi2_ndf:.3f}")

    # 5. Plot distribution and ratio
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 4),
                                    gridspec_kw={'height_ratios': [3, 1]})

    # Upper panel - Monte Carlo vs Theory
    P_mc = O / M
    ax1.bar(L_values, P_mc, width=2, alpha=0.3, color='skyblue', label="Monte Carlo")
    ax1.plot(L_values, P_theory, 'k-', lw=1.5, label="Exact")
    ax1.text(-90, 0.07, fr"$\chi^2/\mathrm{{ndf}}={chi2_ndf:.3f}$")
    ax1.set_ylabel(r"$P_0(L/a)$", fontsize=12)
    ax1.yaxis.set_label_coords(-0.1, 0.5)
    ax1.set_title("Unbiased Distribution")
    ax1.grid(True, alpha=0.3)
    leg = ax1.legend(frameon=True, fontsize=10)
    leg.get_frame().set_edgecolor('k'); leg.get_frame().set_linewidth(0.8)
    ax1.tick_params(axis='both', labelsize=11)
    ax1.grid(True, which='minor', alpha=0.1, linestyle=':')


    # Lower panel - Ratio
    ratio = np.divide(P_mc, P_theory, out=np.zeros_like(P_mc), where=P_theory > 0)
    ax2.plot(L_values, ratio, '-', color='C0', lw=1.5)
    ax2.axhline(1.0, color='k', lw=1)
    ax2.set_xlabel(r"$L/a$", fontsize=12)
    ax2.set_ylabel("Ratio MC/exact", fontsize=11)
    ax2.yaxis.set_label_coords(-0.1, 0.5)
    ax2.set_ylim(0.8, 1.2)
    ax2.minorticks_on(); ax2.grid(True, which='minor', alpha=0.1, linestyle=':')
    ax2.tick_params(axis='both', labelsize=11)
    ax2.grid(True, which='major', alpha=0.3)


    plt.tight_layout()
    plt.savefig("plots/TaskI_unbiased_distribution.png", dpi=160)

    # ================================================================
    # TASK II - REWEIGHTING WITH FORCE
    # ================================================================
    print("=== Task II: Reweighting and Effective Sample Size ===")

    forces = small_forces + large_forces
    mu_eff_values = []

    for f in forces:
        print(f"\nForce f = {f:.2f}")
        # 1. Compute reweighting factors and weighted histogram
        w = band.boltzmann_weights(f, beta=beta)
        Pf_mc = band.weighted_histogram(L_values, w)

        # 2. Analytic biased distribution
        L_vals_th, Pf_th = band.analytic_Pf_L(f, beta=beta)
        assert np.allclose(L_values, L_vals_th)

        # 3. Effective sample size
        w_norm = w / np.sum(w)
        mu_eff = 1.0 / np.sum(w_norm ** 2)
        mu_eff_values.append(mu_eff)
        print(f"Effective samples: {mu_eff:.0f} ({mu_eff/M:.2%})")

        # 4. Plot biased distribution and ratio
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 4),
                                        gridspec_kw={'height_ratios': [3, 1]})
        ax1.bar(L_values, Pf_mc, width=2, alpha=0.3, color='skyblue', label="MC\n(reweighted)")
        ax1.plot(L_values, Pf_th, 'k-', lw=1.5, label="Analytic")
        ax1.set_ylabel(r"$P_f(L/a)$", fontsize=12)
        ax1.yaxis.set_label_coords(-0.1, 0.5)
        ax1.set_title(f"Reweighting under force f = {f}")
        ax1.legend(frameon=True, fontsize=10)
        ax1.grid(True, alpha=0.3)
        leg = ax1.legend(frameon=True, fontsize=10)
        leg.get_frame().set_edgecolor('k'); leg.get_frame().set_linewidth(0.8)
        ax1.tick_params(axis='both', labelsize=11)
        ax1.grid(True, which='minor', alpha=0.1, linestyle=':')


        ratio = np.divide(Pf_mc, Pf_th, out=np.zeros_like(Pf_mc), where=Pf_th > 0)
        ax2.plot(L_values, ratio, '-', color='C0', lw=1.5)
        ax2.axhline(1.0, color='k', lw=1)
        ax2.set_xlabel(r"$L/a$", fontsize=12)
        ax2.set_ylabel("Ratio MC/exact", fontsize=11)
        ax2.yaxis.set_label_coords(-0.1, 0.5)
        ax2.set_ylim(0.8, 1.2)
        ax2.tick_params(axis='both', labelsize=11)
        ax2.minorticks_on(); ax2.grid(True, which='minor', alpha=0.1, linestyle=':')
        ax2.grid(True, which='major', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"plots/TaskII_biased_distribution_f_{f:.2f}.png", dpi=160)

    # Effective sample fraction plot
    mu_eff_values = np.array(mu_eff_values)
    mu_frac = mu_eff_values / M
    plt.figure(figsize=(5, 4))
    ax = plt.gca()
    ax.plot(forces, mu_frac, 'o-', lw=1.5, color='C0')
    ax.set_xlabel("Force f")
    ax.set_ylabel(r"$\mu_{\mathrm{eff}} / M$")
    ax.set_title("Effective fraction of samples vs. force", fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/TaskII_effective_sample_fraction.png", dpi=160)
    
    # ================================================================
    # DIRECT BIASED SAMPLING 
    # ================================================================
    print("=== Task III: Direct Biased Sampling ===")

    f_list = [0.0, 0.1, 0.5, 1.0, 2.0]
    mean_MC, std_MC, mean_th, std_th = [], [], [], []

    # Comparison: full microscopic vs. Hooke's law (Eq.14 vs Eq.16)
    # Continuous range of forces for smooth theory curves
    f_theory = np.linspace(0, max(f_list), 200)
    beta = 1.0 / kBT

    # 1. Full result (Eq.14)
    L_full = N * a * np.tanh(beta * f_theory * a)

    # 2. Linear approximation (Eq.16)
    L_linear = (N * a**2 / kBT) * f_theory


    for f in f_list:
        band_bias = RubberBand(seed, N, a, biased=True, kBT=kBT, force=f)
        Lb = band_bias.sample_biased(M)
        mean_MC.append(np.mean(Lb))
        std_MC.append(np.std(Lb))

        mean_L_th, std_L_th = band_bias.analytic_mean_std(f)
        mean_th.append(mean_L_th)
        std_th.append(std_L_th)

    # Convert to arrays
    mean_MC, std_MC = np.array(mean_MC), np.array(std_MC)
    mean_th, std_th = np.array(mean_th), np.array(std_th)
    
    # --- Plot everything together ---
    plt.figure(figsize=(6, 4))
    plt.plot(f_theory, L_full, 'k-', lw=1.5, label="Analytic (Eq.14)")
    plt.plot(f_theory, L_linear, 'r--', lw=1.2, label="Hooke's law (Eq.16)")
    plt.plot(f_list, mean_MC, 'o', color='steelblue', label="Monte Carlo ⟨L⟩")

    plt.xlabel("Force f", fontsize=12)
    plt.ylabel("⟨L⟩", fontsize=12)
    plt.title("Comparison: Full theory vs Hooke's law", fontsize=12)
    plt.grid(True, which='major', alpha=0.3)
    plt.minorticks_on()
    plt.grid(True, which='minor', alpha=0.1, linestyle=':')
    leg = plt.legend(frameon=True, fontsize=11)
    leg.get_frame().set_edgecolor('k')
    leg.get_frame().set_linewidth(0.8)
    plt.tight_layout()
    plt.savefig("plots/TaskIII_L_vs_force_comparison.png", dpi=300, bbox_inches='tight')

    # ================================================================
    # Fit keff from the linear region using MC means
    # ================================================================
    # choose a small-force set for the linear fit
    f_fit = np.array([x for x in f_list if x <= 0.10])  # up to 0.1 is safely linear
    L_fit = mean_MC[:len(f_fit)]  # first entries correspond to those forces

    # least-squares slope through origin: <L> = s * f
    slope = np.sum(f_fit * L_fit) / np.sum(f_fit**2)
    keff_fit = 1.0 / slope

    # simple uncertainty estimate for slope (through-origin regression)
    resid = L_fit - slope * f_fit
    dof = len(f_fit) - 1
    sigma2 = np.sum(resid**2) / dof if dof > 0 else 0.0
    slope_err = np.sqrt(sigma2 / np.sum(f_fit**2)) if np.sum(f_fit**2) > 0 else 0.0
    keff_fit_err = slope_err / (slope**2) if slope > 0 else 0.0

    keff_theory = kBT / (N * a**2)

    print(f"\n--- Effective spring constant from MC (linear fit) ---")
    print(f"slope ( <L> vs f ) = {slope:.6g}  ->  k_eff,fit = {keff_fit:.6g} ± {keff_fit_err:.2g}")
    print(f"k_eff,theory = {keff_theory:.6g}  ( = kBT / (N a^2) )")

    # plot the fit vs small-force MC points
    f_theory_line = np.linspace(0, max(f_fit), 100)
    L_line_fit = slope * f_theory_line
    L_line_hooke = (N * a**2 / kBT) * f_theory_line  # inverse of keff_theory

    plt.figure(figsize=(6, 4))
    plt.plot(f_fit, L_fit, 'o', color='steelblue', label="MC ⟨L⟩ (fit region)")
    plt.plot(f_theory_line, L_line_fit, '-', color='steelblue', lw=1.5,
            label=fr"MC fit: $\langle L\rangle = ({slope:.3g})\,f$")
    plt.plot(f_theory_line, L_line_hooke, 'r--', lw=1.2, label="Hooke (Eq.16)")
    plt.xlabel("Force f", fontsize=12)
    plt.ylabel("⟨L⟩", fontsize=12)
    plt.title("Linear fit for $k_{\\rm eff}$", fontsize=12)
    plt.grid(True, which='major', alpha=0.3)
    plt.minorticks_on(); plt.grid(True, which='minor', alpha=0.1, linestyle=':')
    leg = plt.legend(frameon=True, fontsize=11); leg.get_frame().set_edgecolor('k'); leg.get_frame().set_linewidth(0.8)
    plt.tight_layout()
    plt.savefig("plots/TaskIII_keff_fit.png", dpi=300, bbox_inches='tight')

    # ================================================================
    # Large-force behavior: P_f(L) shifts and narrows; Hooke breaks down
    # ================================================================
    f_small_demo = 0.05
    f_large_demo = 1.0  

    for f_demo, tag in [(f_small_demo, "small"), (f_large_demo, "large")]:

        # direct biased sampling to build MC P_f(L)
        band_demo = RubberBand(seed, N, a, biased=True, kBT=kBT, force=f_demo)
        L_demo = band_demo.sample_biased(M)

        # analytic distribution on the discrete L grid
        L_grid, Pf_th = band_demo.analytic_Pf_L(f_demo, beta=1.0 / kBT)

        # MC histogram on same grid
        edges = np.concatenate(([L_grid[0] - a], L_grid + a))
        counts, _ = np.histogram(L_demo, bins=edges)
        Pf_mc = counts / M

        # analytic mean (true) and Hooke prediction
        mean_true = N * a * np.tanh((1.0 / kBT) * f_demo * a)
        mean_hooke = (N * a**2 / kBT) * f_demo

        # unified 2-panel layout (as before)
        fig, (ax1, ax2) = plt.subplots(
            2, 1, sharex=True, figsize=(6, 4),
            gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.15}
        )
        # Upper: distribution
        ax1.bar(L_grid, Pf_mc, width=2, alpha=0.3, color='steelblue', edgecolor='none', label="Monte Carlo")
        ax1.plot(L_grid, Pf_th, 'k-', lw=1.3, label="Exact solution")
        ax1.axvline(mean_true, color='k', lw=1.0, linestyle='-', label="Analytic ⟨L⟩")
        ax1.axvline(mean_hooke, color='r', lw=1.0, linestyle='--', label="Hooke ⟨L⟩")
        ax1.set_ylabel(r"$P_f(L/a)$", fontsize=12)
        ax1.set_title(fr"$P_f(L)$ at $f={f_demo}$ ({tag})", fontsize=12)
        ax1.yaxis.set_label_coords(-0.1, 0.5)
        leg = ax1.legend(frameon=True, fontsize=10)
        leg.get_frame().set_edgecolor('k'); leg.get_frame().set_linewidth(0.8)
        ax1.tick_params(axis='both', labelsize=11)
        ax1.grid(True, which='major', alpha=0.3)
        ax1.grid(True, which='minor', alpha=0.1, linestyle=':')

        # Lower: ratio MC/exact
        ratio_demo = np.divide(Pf_mc, Pf_th, out=np.zeros_like(Pf_mc), where=Pf_th > 0)
        ax2.plot(L_grid, ratio_demo, '-', color='steelblue', lw=1.2)
        ax2.axhline(1.0, color='k', lw=1)
        ax2.set_xlabel(r"$L/a$", fontsize=12)
        ax2.set_ylabel("Ratio MC/exact", fontsize=11)
        ax2.yaxis.set_label_coords(-0.1, 0.5)
        ax2.set_ylim(0.8, 1.2)
        ax2.tick_params(axis='both', labelsize=11)
        ax2.grid(True, which='major', alpha=0.3)
        ax2.minorticks_on(); ax2.grid(True, which='minor', alpha=0.1, linestyle=':')

        
        plt.savefig(f"plots/TaskIII_Pf_demo_{tag}_f{f_demo:.2f}.png", dpi=300, bbox_inches='tight')

    plt.show()