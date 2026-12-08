# 03 — Unified Face-Blended IMEX Helmholtz & PCG (M5)

Distilled from Section 3 and Appendix A of the Architecture Specification.

## Face-Blended Pressure Split
End-of-step face pressure: $p_f^{n+1} = p_{f,\text{fast}} + \theta_f \delta p_f$, with $\delta p_i \equiv p_i^{n+1} - p_i^n$, $\delta p_f = \frac{1}{2}(\delta p_i + \delta p_j)$ (exact Voronoi midpoint), and symmetric face weight $\theta_f \in [0, 1]$.

## Galilean-Invariant, Contact-Safe Sensor $\theta_f$
Let $S(z) = 3z^2 - 2z^3$ clamped to $[0, 1]$. On every face $f = (i, j)$:
$$\theta_f = \theta_{\text{stiff},f}\,(1 - \psi_{\text{shock},f})$$
1. **Acoustic-stiffness switch:** $\mathrm{CFL}_{a,f} = \max(c_i, c_j)\,\Delta t / d_f$,
   $$\theta_{\text{stiff},f} = S\!\left(\frac{\mathrm{CFL}_{a,f} - 0.5}{1.0 - 0.5}\right)$$
2. **Compressive Ducros + pressure-jump shock sensor (never density jump!):**
   $$\Phi_{\text{Duc},i} = \frac{\max(-\nabla\cdot\mathbf{u}_i, 0)^2}{(\nabla\cdot\mathbf{u}_i)^2 + \|\boldsymbol{\omega}_i\|^2 + \epsilon_\omega^2}, \qquad \Phi_{\text{Duc},f} = \max(\Phi_{\text{Duc},i}, \Phi_{\text{Duc},j})$$
   $$\sigma_{p,f} = \frac{|p_j - p_i|}{\frac{1}{2}(p_i + p_j)}, \qquad \psi_{\text{shock},f} = \Phi_{\text{Duc},f}\, S\!\left(\frac{\sigma_{p,f} - 0.05}{0.25 - 0.05}\right)$$
   Optional 1-ring dilation keeps the 2-cell shock foot purely explicit ($\theta_f = 0$).
3. **Coupled Global $\Delta t$ Stability Bound:**
   $$\Delta t = \min\!\left(\min_i \frac{C_{\text{conv}} h_i}{\|\mathbf{u}_i - \mathbf{w}_i\| + \epsilon},\; \min_{f:\,\psi_{\text{shock},f} > 0} \frac{C_{\text{exp}} d_f}{\max(c_i, c_j) + \|\mathbf{u}_f - \mathbf{w}_f\|}\right)$$

## Stage B Conservative Implicit Corrector (Eqs. A.1–A.3)
Face mass-flux shift: $\Delta m_f^* \equiv \left[((\rho\mathbf{u})_f^* - \rho_f^*\mathbf{w}_f)\cdot\mathbf{n}_f\right] - F_{\rho,f}^*$, with $(\rho\mathbf{u})_f^* = \frac{1}{2}[(\rho\mathbf{u})_i^* + (\rho\mathbf{u})_j^*]$, $\rho_f^* = \frac{1}{2}(\rho_i^* + \rho_j^*)$.
Face-blended relative mass-flux correction (built-in Rhie-Chow on orthogonal Voronoi bisectors):
$$\Delta m_f(\delta p) = \theta_f \left[ \Delta m_f^* - \Delta t \frac{\delta p_j - \delta p_i}{d_f} \right]$$
Face velocities/enthalpies: $\tilde{\mathbf{u}}_f = \frac{1}{2}(\mathbf{u}_i^* + \mathbf{u}_j^*)$, $\tilde{h}_f = \frac{1}{2}(h_i^* + h_j^*)$, $\tilde{H}_f = \tilde{h}_f + \frac{1}{2}\|\tilde{\mathbf{u}}_f\|^2$.

Conservative updates (strictly telescoping $\Rightarrow$ machine-precision conservation even at finite PCG tolerance $10^{-6}$):
- $V_i^{n+1}\rho_i^{n+1} = V_i^{n+1}\rho_i^* - \Delta t \sum_{f\in\partial V_i} \Delta m_f(\delta p)\,A_f$
- $V_i^{n+1}(\rho\mathbf{u})_i^{n+1} = V_i^{n+1}(\rho\mathbf{u})_i^* - \Delta t \sum_{f\in\partial V_i} (\tilde{\mathbf{u}}_f \Delta m_f(\delta p) + \theta_f \delta p_f \mathbf{n}_f)\,A_f$
- $V_i^{n+1}(\rho E)_i^{n+1} = V_i^{n+1}(\rho E)_i^* - \Delta t \sum_{f\in\partial V_i} (\tilde{H}_f \Delta m_f(\delta p) + \theta_f \delta p_f (\mathbf{w}_f\cdot\mathbf{n}_f))\,A_f$

## Enthalpy-Weighted SPD Helmholtz System (Eq. A.5)
$$\frac{V_i^{n+1}}{(\gamma_i - 1)\Delta t^2}\,\delta p_i - \sum_{f\in\partial V_{i,\text{int}}} \theta_f \tilde{h}_f \frac{A_f}{d_f}(\delta p_j - \delta p_i) + \sum_{f\in\partial V_{i,\text{open}}} \frac{\theta_f \tilde{h}_f A_f}{c_f \Delta t}\,\delta p_i = b_{i,\text{lin}} + R_{i,\text{NL}}(\delta p^{(m)})$$
where:
$$b_{i,\text{lin}} = \frac{V_i^{n+1}}{(\gamma_i - 1)\Delta t^2}(p_i^* - p_i^n) - \frac{1}{\Delta t}\sum_{f\in\partial V_{i,\text{int}}} \theta_f \tilde{h}_f \Delta m_f^* A_f + \frac{1}{\Delta t}\sum_{f\in\partial V_{i,\text{open}}} \frac{\theta_f \tilde{h}_f A_f}{c_f}\left[(p_{\text{ref}} - p_{f,\text{fast}}) + \rho_f c_f (u_{n,f}^* - u_{n,\text{ref}})\right]$$
and optional Picard nonlinear residual ($m=0 \Rightarrow R_{i,\text{NL}} = 0$; 1–2 sub-iterations for strong gradients):
$$R_{i,\text{NL}} = -\frac{1}{\Delta t}\sum_f \frac{1}{2}\|\tilde{\mathbf{u}}_f - \mathbf{u}_i^*\|^2 \Delta m_f A_f - \frac{1}{\Delta t}\sum_f \theta_f \delta p_f ((\mathbf{w}_f - \mathbf{u}_i^*)\cdot\mathbf{n}_f) A_f - \frac{V_i^{n+1}}{2\Delta t^2}\rho_i^{(m)}\|\mathbf{u}_i^{(m)} - \mathbf{u}_i^*\|^2$$

## Linear Solver Baseline
- **Device-resident PCG** (matrix-free face-loop SpMV or CSR SpMV + Jacobi / polynomial preconditioner) implemented in pure Julia on `KernelAbstractions`.
- Matrix is strictly SPD across density/temperature jumps, enclosed cavities, internal ducts, and open external flows.
- Escalation gate: only consider AMG if PCG exceeds 150–200 iterations or $> 30\%$ step wall time on $\text{Ma}=0.05$, $\mathrm{CFL}_a > 20$ TGV / deep halo benchmarks.

## M5 Exit Gates
- 3D Taylor-Green Vortex at $\mathrm{Ma} = 0.05$, $\mathrm{CFL}_a > 20$: stable under single global $\Delta t$, $< 2\%$ peak dissipation error, $\nabla_h \cdot \mathbf{u}^{n+1} = O(\mathrm{Ma}^2)$.
- Mach 2–3 blunt-body bow shock + subsonic stagnation zone: smooth $\theta_f$ transition, zero pressure glitches, exact Rankine-Hugoniot standoff, machine-precision total energy conservation.
- Uniform moving free-stream yields $\mathbf{b}_{\text{lin}} = \mathbf{0} \Rightarrow \delta\mathbf{p} = \mathbf{0}$ to machine precision.
