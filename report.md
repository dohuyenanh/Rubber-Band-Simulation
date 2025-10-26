# Rubber Band Simulation Project

**Author:** Huyen Anh Do  

---

## 1. Introduction

This project models a one-dimensional rubber band made of **N small links**.  
Each link can point either to the right (+1) or to the left (−1).  
The total length **L** of the chain depends on how many links point to the right.

When a pulling force **f** is applied, more links tend to point to the right.  
This connects the **random motion of each link** (microscopic level)  
to the **elastic behavior of the whole chain** (macroscopic level).

We use **Boltzmann statistics** to give higher probability to states  
that align with the external force.

Unless otherwise stated, all simulations use  
\( N = 100 \), \( a = 1.0 \), and \( k_B T = 1.0 \) (so \( \beta = 1.0 \)).

---

## 2. Theory

### 2.1 Mean Length

For a single link, the probability to point in the + direction is

\[
p_+(f) = \frac{1}{2}\left(1 + \tanh(\beta f a)\right) \tag{12}
\]

where  
- \( a \): length of one link  
- \( f \): external pulling force  
- \( \beta = \frac{1}{k_B T} \)

The average total length of the chain is

\[
\langle L \rangle = N a \tanh(\beta f a) \tag{14}
\]

This is the **full analytic result** from the handout.

---

### 2.2 Small-Force Limit (Hooke’s Law)

For small forces (\( \beta f a \ll 1 \)),

\[
\tanh(\beta f a) \approx \beta f a
\]

so that

\[
\boxed{\langle L \rangle \approx \frac{N a^2}{k_B T} f} \tag{16}
\]

In this limit, the rubber band behaves like a **spring**,  
with the effective spring constant

\[
k_{\text{eff}} = \frac{k_B T}{N a^2}
\]

---

### 2.3 Boltzmann Distribution

Each microstate has probability

\[
P_f(L) = \frac{\Omega(L) \, e^{\beta f L}}{Z(f)} \tag{10}
\]

where  
\(\Omega(L)\) is the number of microstates with total length \(L\),  
and \(Z(f)\) is the normalization constant (partition function).

For the **unbiased case** (\( f = 0 \)):

\[
P_0(L) = \frac{1}{2^N} \binom{N}{n}, \qquad L = a (2n - N) \tag{5}
\]

---

## 3. Task I – Unbiased Sampling

**Goal:**  
Check that random sampling without any force gives the correct theoretical distribution.

**Method:**  
- Generate M random chains where each link is +1 or −1 with equal probability.  
- Measure the total length \( L \) for each chain.  
- Compare the histogram to the exact binomial formula.

**Equation used:**

\[
P_0(L) = \frac{1}{2^N} \binom{N}{n}, \qquad L = a(2n - N)
\]

**Result plot:**  
![Unbiased Distribution](plots/TaskI_unbiased_distribution.png)

**Interpretation:**  
The histogram of Monte Carlo (MC) data overlaps very well with the theoretical curve \( P_0(L) \).  
This shows that our random sampling reproduces the expected binomial distribution of the end-to-end length \( L \).  
The value of \( \chi^2/\mathrm{ndf} \approx 1 \) confirms that the simulation is statistically consistent with theory.  
The ratio plot fluctuates close to 1, proving that the unbiased model is implemented correctly.

---

## 4. Task II – Reweighting

**Goal:**  
Use the unbiased data to estimate results for different forces \( f \)  
without generating new samples.

Each sample is given a **Boltzmann weight**

\[
w_i = e^{\beta f L_i}
\]

The analytic biased distribution is then

\[
P_f(L) = \frac{P_0(L) \, e^{\beta f L}}{\sum_{L'} P_0(L') \, e^{\beta f L'}} \tag{11}
\]

---

### Example Results

| Force f | Plot |
|----------|------|
| 0.05 | ![f=0.05](plots/TaskII_biased_distribution_f_0.05.png) |
| 0.10 | ![f=0.10](plots/TaskII_biased_distribution_f_0.10.png) |
| 0.50 | ![f=0.50](plots/TaskII_biased_distribution_f_0.50.png) |
| 1.00 | ![f=1.00](plots/TaskII_biased_distribution_f_1.00.png) |

**Effective sample size:**

\[
\mu_{\text{eff}} = \frac{1}{\sum_i (w_i / \sum_j w_j)^2}
\]

**Plot:**  
![Effective samples](plots/TaskII_effective_sample_fraction.png)

**Interpretation:**  
For small \( f \), the reweighted Monte Carlo agrees very well with the theory.  
At larger forces (\( f > 0.2 \)), the distribution becomes narrower and shifts toward positive \( L \) because the force stretches the chain.  
However, only a few unbiased samples have large \( L \), so the weights \( e^{\beta f L} \) differ by many orders of magnitude.  
This causes strong statistical noise and loss of accuracy.  
The plot of \( \mu_{\text{eff}} / M \) shows that the effective fraction of samples decreases quickly as \( f \) increases, confirming that reweighting becomes unreliable for large forces.

---

## 5. Task III – Direct Biased Simulation

**Goal:**  
Generate new samples directly using the biased probability \( p_+(f) \).

**Equations used:**

\[
\langle L \rangle = N a \tanh(\beta f a), \qquad
k_{\text{eff,theory}} = \frac{k_B T}{N a^2}
\]

---

### (a) Linear Fit and Effective Spring Constant

![keff fit](plots/TaskIII_keff_fit.png)

**Interpretation:**  
The blue dots are Monte Carlo averages for small forces.  
The fitted line gives \( \langle L \rangle = (99.9)f \),  
so the effective spring constant agrees with the theoretical value  
\( k_{\text{eff,theory}} = \frac{k_B T}{N a^2} \).  
This confirms that the chain behaves like a Hookean spring in the small-force limit.

---

### (b) Comparison Over Full Force Range

![L vs f](plots/TaskIII_L_vs_force_comparison_with_errorbars.png)

**Interpretation:**  
The analytic curve (Eq. 14) and the Hooke’s law line (Eq. 16) agree at small \( f \).  
For larger \( f \), the analytic curve bends and saturates near the full chain length \( L = Na \),  
while Hooke’s law continues to rise linearly.  
This shows the breakdown of linear elasticity as the polymer approaches full extension.  
Monte Carlo points with error bars match the analytic theory,  
and the inset zoom (in the combined figure below) highlights the perfect agreement in the linear region used for fitting \( k_\mathrm{eff} \).

**Combined “big picture” plot:**  
![L vs f combined](plots/TaskIII_L_vs_force_comparison_with_inset.png)

---

### (c) Small vs Large Force Behavior

| Case | Plot |
|-------|------|
| Small force (f = 0.05) | ![Pf small](plots/TaskIII_Pf_demo_small_f0.05.png) |
| Large force (f = 1.0) | ![Pf large](plots/TaskIII_Pf_demo_large_f1.00.png) |

**Interpretation:**  
At \( f = 0.05 \), the distribution is wide and centered near zero: the chain fluctuates freely.  
At \( f = 1.0 \), it becomes narrow and strongly shifted to positive \( L \),  
meaning the chain is nearly fully stretched and the linear approximation no longer applies.  
The red dashed line (Hooke’s law) lies far from the peak, showing how the simple spring model breaks down in the nonlinear regime.

---

## 6. Summary

- **Task I:** Verified the unbiased sampling reproduces the correct binomial distribution.  
- **Task II:** Demonstrated that reweighting accurately predicts small-force behavior but fails when only a few samples dominate.  
- **Task III:** Confirmed the theoretical prediction of \( k_\mathrm{eff} \) and illustrated the transition from linear elasticity to nonlinear saturation at large \( f \).  

Together, these results provide a full picture of **entropic elasticity** and its limits.

---

## 7. Technical Notes

Both `main.py` and `main.ipynb` have the same logic.  
The notebook version is more flexible because you can run each task separately  
without re-running the entire program (Task III takes the longest).

**Parameters used**
- \( N = 100 \)
- \( a = 1.0 \)
- \( k_B T = 1.0 \)
- \( \beta = 1.0 \)

**Dependencies**
- Python 3.10 or newer  
- numpy  
- matplotlib

**How to run**
```bash
python3 main.py
```